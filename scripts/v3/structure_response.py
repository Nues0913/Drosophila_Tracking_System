"""Paired sensory histories and membrane transplants on frozen VO2. No training."""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_v3.circuit import GRAPH, SPEED, STEER, fingerprint, load_circuit
from flytrack_v3.cpu import ScipyInference

from scripts.v3.circuit_audit import REGISTRY, decode
from scripts.v3.circuit_io import write_new

PAIRS = ("odor_side", "odor_level", "wind")
CELLS = ("EPG", "PFNa", "hDeltaC", "FC2B", "PFL3", "speed_DN")
CONTROLS = (3901, 3902, 3903)
DELAY = (1, 5, 10, 20, 40, 80)
ACTIVE = 20


def observations(contract, active):
    # Wind magnitude is the protocol's 0.5 m/s. Positive angle is left.
    theta = np.array([0, 0, 0, 0, 30, -30] if active else [0] * 6)
    angle = theta[:, None] + contract.antenna_angle_deg * np.array([-1, 1])
    wind = np.cos(np.deg2rad(angle)) * 0.5 / contract.wind_reference_m_s
    odor = [[0.45, 0.15], [0.15, 0.45], [0.45, 0.45], [0.15, 0.15], [0.3, 0.3], [0.3, 0.3]]
    return dict(
        vision=torch.full((6, 2, contract.n_ommatidia), 0.5),
        wind=torch.tensor(wind, dtype=torch.float32),
        odor=torch.tensor(odor) if active else torch.full((6, 2), 0.3),
        valid=torch.ones(6, 4),
    )


def codes(p):
    sensory = p.initial_sensory_state(6, "cpu")
    stream = []
    width = p.encoder.layout.widths
    odor = slice(sum(width[:2]), sum(width[:3]))
    chem = torch.zeros(p.code_size, dtype=torch.bool)
    chem[odor] = True
    for active, n in ((True, ACTIVE), (False, max(DELAY))):
        obs = observations(p.contract, active)
        for _ in range(n):
            code, sensory = p.sense(obs, sensory)
            if not active:
                # Only different ORN adaptation in the high/low pair may survive.
                torch.testing.assert_close(code[::2, ~chem], code[1::2, ~chem], rtol=0, atol=0)
                torch.testing.assert_close(code[[0, 4]], code[[1, 5]], rtol=0, atol=0)
            stream.append(code)
    result = torch.stack(stream)
    if not torch.isfinite(result).all() or torch.equal(result[ACTIVE, 2], result[ACTIVE, 3]):
        raise ValueError("invalid encoded history")
    return result


def control_masks(names, sign):
    """Three independently drawn controls per site with identical sign counts."""
    sites = {k: np.isin(names, SPEED) if k == "speed_DN" else names == k for k in CELLS}
    allowed = ~np.isin(names, tuple(STEER) + CELLS)
    result = {}
    for name, mask in sites.items():
        if not mask.any() or not np.isin(sign[mask], [-1, 1]).all():
            raise ValueError("empty or unsigned target")
        result[name] = mask
        for seed in CONTROLS:
            rng = np.random.default_rng(np.random.SeedSequence([seed, CELLS.index(name)]))
            draw = np.zeros_like(mask)
            for direction in (-1, 1):
                n = int((mask & (sign == direction)).sum())
                draw[
                    rng.choice(np.flatnonzero(allowed & (sign == direction)), n, replace=False)
                ] = True
            result[f"{name}_{seed}"] = draw
    return result


def transplant(states, masks):
    """Row pairs hold two real states. Swap each pair in both directions."""
    other = states.view(3, 2, -1).flip(1).reshape_as(states)
    sham = states.clone()
    restored = other.clone()
    restored.copy_(states)
    rows = dict(
        reference=states, sham=sham, restored=restored, central=other, orn=states, both=other
    )
    for k, m in masks.items():
        x = states.clone()
        x[:, m] = other[:, m]
        rows[k] = x
    return rows


def measure_step(p, code, state):
    step = p.forward_code(code, state)
    dn = step.aux["dn_rates"]
    action = step.dist.mode()
    error = (action - decode(p, dn)).abs().max().item()
    if not torch.isfinite(step.central_state).all() or not error <= 2e-5:
        raise ValueError(f"nonfinite state or DN mismatch: {error}")
    return step.central_state, action, dn, error


def potential(recipient, donor, masks):
    """Post-registration diagnostic, reported separately from action effects."""
    delta = (recipient - donor).abs()
    return {
        "network_max": delta.amax(dim=1).tolist(),
        **{name: delta[:, masks[name]].mean(dim=1).tolist() for name in CELLS},
    }


def response(p, stream, masks):
    state = p.initial_central_state(6, "cpu")
    active = []
    peak_error = 0.0
    for code in stream[:ACTIVE]:
        state, action, _, err = measure_step(p, code, state)
        peak_error = max(peak_error, err)
        active.append(action[::2] - action[1::2])
    active = torch.stack(active)
    rows = transplant(state, masks)
    indices = {k: i for i, k in enumerate(rows)}
    voltage = {0: potential(state, rows["central"], masks)}
    # Sensor code donors change only in the ORN and combined arms.
    order = torch.arange(6).expand(len(rows), -1).clone()
    swap = torch.arange(6) ^ 1
    for name in ("orn", "both"):
        order[indices[name]] = swap
    state = torch.cat(list(rows.values()))
    delays = {}
    for i, code in enumerate(stream[ACTIVE:], 1):
        state, action, dn, err = measure_step(p, code[order.flatten()], state)
        peak_error = max(peak_error, err)
        for value in (state, action, dn):
            x = value.view(len(rows), 6, -1)
            for k in ("sham", "restored"):
                torch.testing.assert_close(x[indices[k]], x[0], rtol=0, atol=0)
            torch.testing.assert_close(x[indices["both"]], x[0][swap], rtol=0, atol=0)
        if i in DELAY:
            voltage[i] = potential(
                state[:6], state.view(len(rows), 6, -1)[indices["central"]], masks
            )
            x = action.view(len(rows), 6, 2)
            effects = x - x[:1]
            dn_change = (dn.view(len(rows), 6, -1) - dn[:6]).abs().amax(dim=-1)
            delays[i] = {
                k: {"action": effects[j].tolist(), "dn_abs_max": dn_change[j].tolist()}
                for j, k in enumerate(rows)
            }
    return {
        "active_peak_abs": active.abs().amax(0).tolist(),
        "active_last": active[-1].tolist(),
        "active": active.tolist(),
        "history": delays,
        "potential": voltage,
        "decode_error": peak_error,
    }


@torch.no_grad()
def study(models):
    results = {}
    for seed in range(1, 6):
        circuit = load_circuit(models, REGISTRY, "VO2", seed)
        p = circuit.policy
        before = fingerprint(p.state_dict())
        p.refresh_rest_state(full=True)
        g = p.graph
        masks = control_masks(g.type_names[g.type_index], g.sign)
        stream = codes(p)
        if seed == 1:
            digest = fingerprint({"code": stream})
            controls = {k: g.node_ids[m].tolist() for k, m in masks.items()}
        if fingerprint({"code": stream}) != digest:
            raise ValueError("sensory code changed across seeds")
        result = response(p, stream, masks)
        if fingerprint(p.state_dict()) != before:
            raise ValueError("policy changed during study")
        results[seed] = {"sha256sums": circuit.parent_digest, "weights": before, **result}
        print(seed, result["active_peak_abs"], result["decode_error"], flush=True)
    return {
        "graph": GRAPH,
        "code_sha256": digest,
        "pairs": PAIRS,
        "cells": controls,
        "seeds": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ScipyInference():
        print(write_new(args.out, study(args.models)))
