"""Audit the observation-to-DN route on the exact circuit loaded for inference."""

from __future__ import annotations

import argparse
import gc
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import (
    PRIMARY,
    SPEED,
    STEER,
    STRUCTURAL,
    changes,
    check_anatomy,
    fingerprint,
    frozen_fingerprint,
    load_circuit,
)
from flytrack_v3.narrow import NarrowInference

from scripts.v3.circuit_io import ROOT, write_new

REGISTRY = ROOT / "configs/v3/backbones.json"


def decode(p, rates):
    """Equations 9 and 10, without calling the actor's decoder or its projection matrices."""
    d = p.readout
    ids = p.graph.node_ids[d.node_indices.cpu().numpy()].tolist()
    normalized = (rates.double() - d.rate_mean.double()) / d.rate_scale.double()
    turn = d.turn_bias.double()
    speed = d.speed_bias.double()
    for label, (left, right) in STEER.items():
        lft, rgt = normalized[:, ids.index(left)], normalized[:, ids.index(right)]
        turn = turn + (lft - rgt) * d.steer_weight[d.steer_types.index(label)].double()
        if label in SPEED:
            speed = speed + (lft + rgt) * d.speed_weight[d.speed_types.index(label)].double()
    return torch.stack((0.5 * speed.sigmoid(), 1.5 * turn.tanh()), dim=1)


def stimulus(circuit, rng, tick):
    def sample(*shape):
        return torch.rand(*shape, generator=rng, device=rng.device)

    obs = dict(
        vision=sample(1, 2, circuit.contract.n_ommatidia),
        odor=sample(1, 2),
        wind=sample(1, 2) * 2 - 1,
        valid=torch.ones(1, 4, device=rng.device),
    )
    if tick >= 2:
        obs["valid"][:, tick % 4] = 0.0
    return obs


def different(obs, tick):
    """Change values and flags independently of the previous history."""
    return dict(
        vision=1 - obs["vision"],
        odor=(1 - obs["odor"]) * 0.01,
        wind=-obs["wind"],
        valid=1 - obs["valid"] if tick % 2 else obs["valid"],
    )


def identical(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=False)


@torch.no_grad()
def audit(circuit, steps=8):
    if steps < 6:
        raise ValueError("include every missing-sensor case")
    p = circuit.policy
    check_anatomy(p, circuit.structural_control)
    before = frozen_fingerprint(p), fingerprint(changes(p))
    device = p.log_std.device
    seed = 8700 + p.config.init_seed
    generator = torch.Generator(device=device).manual_seed(seed)
    p.refresh_rest_state(full=True)
    initial = circuit.initial_state(1, device)
    states = [initial, initial]
    first = stimulus(circuit, generator, 0)
    expected = circuit(first, initial)
    # The readout must not change when the rest of the network changes and
    # the ten DN voltages are held fixed. These hooks are never exported.
    seen = []
    dc = p.readout.node_indices
    nonseed = torch.ones(p.graph.n_nodes, device=device, dtype=torch.bool)
    nonseed[p.projection.seed_indices] = False

    def check_input(module, args, value):
        seen.append(value.detach().clone())

    def hold(module, args, value):
        result = value.clone()
        result[:, dc] = initial[1][:, dc]
        return result

    peak = effect = 0.0
    handle = p.projection.register_forward_hook(check_input)
    try:
        for k in range(steps):
            a = first if k == 0 else stimulus(circuit, generator, k)
            b = different(a, k)
            u, states[0], rates = circuit(a, states[0])
            v, states[1], _ = circuit(b, states[1])
            effect = max(effect, (u - v).abs().max().item())
            direct = decode(p, rates)
            peak = max(peak, (u.double() - direct).abs().max().item())
            torch.testing.assert_close(u.double(), direct, rtol=1e-5, atol=1e-6)
    finally:
        handle.remove()
    currents = torch.cat(seen)
    if len(seen) != 2 * steps or currents[:, nonseed].count_nonzero() or not effect > 0:
        raise ValueError("missing sensory response or non-seed input current")
    handle = p.core.register_forward_hook(hold)
    try:
        for k in range(steps):
            a = stimulus(circuit, generator, k)
            b = different(a, k)
            u, states[0], rates = circuit(a, states[0])
            v, states[1], other = circuit(b, states[1])
            identical((u, rates), (v, other))
            identical(rates, p.core.rates(initial[1])[:, dc])
    finally:
        handle.remove()
    if torch.equal(states[0][1], states[1][1]):
        raise ValueError("DN hold did not separate the remaining neural states")
    mask = torch.ones(1, dtype=torch.bool, device=device)
    for state in states:
        identical(circuit(first, state, mask), expected)
    padded = dict(first, wind=torch.zeros_like(first["wind"]), valid=first["valid"].clone())
    padded["valid"][:, 3] = 0
    puff = dict(vision=first["vision"], odor=first["odor"], valid=first["valid"][:, :3])
    identical(circuit(puff, initial), circuit(padded, initial))
    try:
        circuit(dict(first, target_pose=torch.zeros(1, 3, device=device)), initial)
    except ValueError as exc:
        if "keys" not in str(exc):
            raise
    else:
        raise ValueError("privileged key accepted")
    if before != (frozen_fingerprint(p), fingerprint(changes(p))):
        raise ValueError("audit altered model")
    return dict(
        variant=p.variant,
        train_seed=p.config.init_seed,
        source=circuit.parent_digest,
        graph=p.graph.source_sha256,
        structural_control=circuit.structural_control,
        nodes=p.graph.n_nodes,
        edges=p.graph.n_edges,
        input_nodes=int(np.count_nonzero(p.graph.input_mask)),
        enabled=p.encoder.enabled.tolist(),
        active_dynamics=before[1],
        frozen=before[0],
        stimulus_seed=seed,
        steps=steps,
        max_dn_formula_error=peak,
        max_unclamped_action_difference=effect,
        fixed_dn_action_difference=0.0,
        outputs_depend_only_on_dn_in_probe=True,
        nonseed_current_count=0,
        state_reset_equal=True,
        absent_wind_equal=True,
        privileged_rejected=True,
        steering=p.readout.steer_body_ids,
        speed=p.readout.speed_body_ids,
    )


def run(models, out, variants, seeds, narrow, device):
    if narrow and device != "cpu":
        raise ValueError("narrow CSR is a CPU path")
    torch.set_num_threads(1)
    rows = []
    with NarrowInference(narrow) if narrow else nullcontext():
        for v in variants:
            for s in seeds:
                c = load_circuit(models, REGISTRY, v, s, device, structural_control=v in STRUCTURAL)
                evidence = audit(c)
                rows.append(evidence)
                print("AUDITED", v, s, evidence["max_dn_formula_error"], flush=True)
                del c
                gc.collect()
    write_new(
        out,
        dict(
            purpose="development",
            registry=file_sha256(REGISTRY),
            device=device,
            torch=str(torch.__version__),
            narrow=file_sha256(narrow) if narrow else None,
            rows=rows,
        ),
    )
    print("VERIFIED", len(rows), file_sha256(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--narrow", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--variants", nargs="+", choices=PRIMARY + STRUCTURAL, default=PRIMARY)
    parser.add_argument("--seeds", type=int, nargs="+", choices=range(1, 6), default=range(1, 6))
    run(**vars(parser.parse_args()))
