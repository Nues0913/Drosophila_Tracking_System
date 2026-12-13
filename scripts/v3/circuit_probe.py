"""Offline development controls on the same frozen receptor sequence.

These are model perturbations, not closed-loop success estimates. Each branch
starts from one saved central state. Neither interventions nor labels are part
of an exported actor.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint, load_circuit
from flytrack_v3.lesions import (
    BALANCE_TOLERANCE,
    NoMatch,
    Perturbation,
    absolute_weights,
    cells,
    feedback_sets,
    matched_cells,
    matched_edges,
    pathway,
)
from flytrack_v3.narrow import NarrowInference

from scripts.v3.circuit_audit import REGISTRY, identical
from scripts.v3.circuit_data import training_set
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV, settings


def cases(policy, cfg, selected=None):
    """Build comparisons from the actual policy, retaining unavailable arms explicitly."""
    graph = policy.graph
    motor = policy.readout.node_indices.cpu().numpy()
    absolute = absolute_weights(policy)
    for cell in cfg["cells"]:
        target = cells(graph, cell)
        yield f"silence/{cell}", dict(silence=target)
        seen = {}
        for seed in cfg["graph_seeds"]:
            name = f"matched_silence/{cell}/{seed}"
            if selected is not None and name not in selected:
                continue
            try:
                ids = matched_cells(graph, target, seed, motor)
            except NoMatch as exc:
                yield name, {"unavailable": str(exc)}
            else:
                identity = tuple(ids)
                if identity in seen:
                    yield name, {"unavailable": f"same cells as {seen[identity]}"}
                else:
                    seen[identity] = name
                    yield name, dict(silence=ids)
    for source, dest in cfg["pathways"]:
        target = pathway(graph, source, dest)
        yield f"cut/{source}-{dest}", dict(cut=target)
        for seed in cfg["graph_seeds"]:
            name = f"matched_cut/{source}-{dest}/{seed}"
            if selected is not None and name not in selected:
                continue
            try:
                ids = matched_edges(graph, target, seed, absolute=absolute)
            except NoMatch as exc:
                yield name, {"unavailable": str(exc)}
            else:
                yield name, dict(cut=ids, matched_to=target)
    for seed in cfg["graph_seeds"]:
        yield f"rewire/{seed}", dict(swap=seed)
    if selected is None or any("feedback/" in name for name in selected):
        feedback = feedback_sets(graph, "PFNa", cfg["graph_seeds"], absolute=absolute)
        yield from feedback.items()
        loop = feedback["feedback/PFNa"]["loop"]
        for seed in loop["missing_seeds"]:
            yield f"matched_feedback/PFNa/{seed}", {"unavailable": loop["warning"]}


def response(policy, codes, initial, trial=None):
    voltage = initial
    commands, neurons = [], []
    for code in codes.unbind(1):
        if trial is not None:
            action, voltage, rates = trial.advance(policy, code, voltage)
        else:
            result = policy.forward_code(code, voltage)
            voltage = result.central_state
            rates = result.aux["dn_rates"]
            action = result.dist.mode()
        commands.append(action)
        neurons.append(rates)
    return torch.stack(commands, 1), torch.stack(neurons, 1), voltage


def difference(first, second):
    delta = (first[0] - second[0]).abs()
    rates = (first[1] - second[1]).abs()
    if not delta.isfinite().all() or not rates.isfinite().all():
        raise ValueError("non-finite intervention")
    return dict(
        steps=delta.size(1),
        mean_speed_m_s=float(delta[..., 0].mean()),
        mean_turn_rad_s=float(delta[..., 1].mean()),
        peak_speed_m_s=float(delta[..., 0].max()),
        peak_turn_rad_s=float(delta[..., 1].max()),
        mean_dn_abs=float(rates.mean()),
        peak_dn_abs=float(rates.max()),
    )


@torch.no_grad()
def probe(circuit, codes, onset, cfg, window):
    p = circuit.policy
    if not 0 < onset < codes.shape[1] or window < 1 or onset + window > codes.shape[1]:
        raise ValueError("missing paired history")
    original_hashes = frozen_fingerprint(p), fingerprint(changes(p))
    rest = p.refresh_rest_state(full=True)
    history = codes[:, :onset]
    future = codes[:, onset:]
    neutral = Perturbation.create(p)
    state = response(p, history, rest, neutral)[2]
    reference = response(p, future[:, :window], state)
    sham = response(p, future[:, :window], state, neutral)
    identical(sham, reference)
    # Reverse only the history of receptor codes, then feed both copies the
    # identical suffix. No variable outside the core can carry this difference.
    alt = response(p, history.flip(1), rest, neutral)[2]
    natural = response(p, future, state, neutral)
    other = response(p, future, alt, neutral)
    reset = response(p, future, rest, neutral)
    same = response(p, future, rest.clone(), neutral)
    identical(reset, same)
    memory = []
    for steps in cfg["delayed_steps"]:
        if steps > future.shape[1]:
            continue
        diff = (natural[0][:, steps - 1] - other[0][:, steps - 1]).abs()
        reset_effect = (natural[0][:, steps - 1] - reset[0][:, steps - 1]).abs()
        memory.append(
            dict(
                steps=steps,
                delay_s=0.05 * steps,
                reversed_speed_m_s=float(diff[0, 0]),
                reversed_turn_rad_s=float(diff[0, 1]),
                reset_speed_m_s=float(reset_effect[0, 0]),
                reset_turn_rad_s=float(reset_effect[0, 1]),
            )
        )
    g = p.graph
    seeds = np.flatnonzero(g.input_mask)
    isolated = Perturbation.create(p, cut=np.flatnonzero(np.isin(g.pre, seeds)))
    used = future[:, :window]
    first = response(p, used, state, isolated)
    swapped = response(p, used.flip(1), state, isolated)
    identical(first[:2], swapped[:2])
    if torch.equal(first[2], swapped[2]):
        raise ValueError("input controls did not alter any neural state")
    effects = {}
    for key, params in cases(p, cfg):
        if "unavailable" in params:
            effects[key] = dict(available=False, reason=params["unavailable"])
            continue
        trial = Perturbation.create(p, **params)
        result = response(p, used, state, trial)
        effects[key] = dict(
            available=True, mask=trial.description, effect=difference(reference, result)
        )
        print(
            "TESTED",
            key,
            round(effects[key]["effect"]["mean_speed_m_s"], 7),
            round(effects[key]["effect"]["mean_turn_rad_s"], 7),
            flush=True,
        )
    identical(reference, response(p, used, state))
    if (frozen_fingerprint(p), fingerprint(changes(p))) != original_hashes:
        raise ValueError("interventions changed the original policy")
    return dict(
        onset=onset,
        window=window,
        stimuli=codes.shape[1],
        sham_identical=True,
        original_restored=True,
        all_seed_outputs_cut=isolated.description["edges"],
        all_seed_outputs_cut_equal=True,
        reset_eliminated_history=True,
        memory=memory,
        edge_balance_tolerance=BALANCE_TOLERANCE,
        interventions=effects,
    )


def run(models, training, out, seed, narrow, window, vectors):
    cfg = settings()[0]["interventions"]
    torch.set_num_threads(1)
    with NarrowInference(narrow) if narrow else nullcontext():
        c = load_circuit(models, REGISTRY, "VO2", seed)
        batch, manifests = training_set(c, [training], "cpu")
        m = manifests[0]
        if len(m["episodes"]) != 1:
            raise ValueError("use a dedicated single episode for this diagnostic")
        if vectors is not None:
            restore_vectors(c, vectors)
        steps = int(batch["live"].sum())
        codes = batch["code"].flatten(0, 1)[:steps][None]
        occluded = batch["occluded"].flatten()[:steps]
        if not occluded.any():
            raise ValueError("a hidden-target segment is required")
        onset = int(occluded.nonzero()[0, 0])
        if not occluded[onset : onset + window].all():
            raise ValueError("requested samples are outside the occlusion")
        result = probe(c, codes, onset, cfg, window)
    record = dict(
        study="development_open_loop",
        protocol=file_sha256(DEV),
        train_seed=seed,
        episode=m["episodes"][0],
        world=m["world"],
        training_data=m["sha256"],
        parent=c.parent_digest,
        dynamics=fingerprint(changes(c.policy)),
        **result,
    )
    print("SAVED", write_new(out, record))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "training", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--narrow", type=Path)
    p.add_argument("--vectors", type=Path)
    p.add_argument("--window", type=int, default=32)
    run(**vars(p.parse_args()))
