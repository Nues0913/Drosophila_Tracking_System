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
LEVELS = tuple(
    (high, low, background)
    for high, low in ((0.45, 0.15), (0.045, 0.015), (0.0045, 0.0015))
    for background in (0.3, 0.03, 0.0)
)


def observations(contract, active, levels=False):
    # Wind magnitude is the protocol's 0.5 m/s. Positive angle is left.
    n = 2 * len(LEVELS if levels else PAIRS)
    theta = np.array([0, 0, 0, 0, 30, -30] if active and not levels else [0] * n)
    angle = theta[:, None] + contract.antenna_angle_deg * np.array([-1, 1])
    wind = np.cos(np.deg2rad(angle)) * 0.5 / contract.wind_reference_m_s
    if levels:
        odor = [[v if active else bg] * 2 for high, low, bg in LEVELS for v in (high, low)]
    elif active:
        odor = [[0.45, 0.15], [0.15, 0.45], [0.45, 0.45], [0.15, 0.15], [0.3, 0.3], [0.3, 0.3]]
    else:
        odor = [[0.3, 0.3]] * n
    return dict(
        vision=torch.full((n, 2, contract.n_ommatidia), 0.5),
        wind=torch.tensor(wind, dtype=torch.float32),
        odor=torch.tensor(odor),
        valid=torch.ones(n, 4),
    )


def codes(p, levels):
    sensory = p.initial_sensory_state(2 * len(LEVELS if levels else PAIRS), "cpu")
    stream = []
    width = p.encoder.layout.widths
    odor = slice(sum(width[:2]), sum(width[:3]))
    chem = torch.zeros(p.code_size, dtype=torch.bool)
    chem[odor] = True
    for active, n in ((True, ACTIVE), (False, max(DELAY))):
        obs = observations(p.contract, active, levels)
        for _ in range(n):
            code, sensory = p.sense(obs, sensory)
            if not active:
                # Only different ORN adaptation can distinguish high/low histories.
                torch.testing.assert_close(code[::2, ~chem], code[1::2, ~chem], rtol=0, atol=0)
                same = (
                    [2 * i for i, (_, _, bg) in enumerate(LEVELS) if bg == 0] if levels else [0, 4]
                )
                torch.testing.assert_close(code[same], code[[i + 1 for i in same]], rtol=0, atol=0)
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
    other = states[torch.arange(len(states)) ^ 1]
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
        **{name: delta[:, masks[name]].mean(dim=1).tolist() for name in CELLS if name in masks},
    }


def response(p, stream, masks):
    n = stream.shape[1]
    state = p.initial_central_state(n, "cpu")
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
    order = torch.arange(n).expand(len(rows), -1).clone()
    swap = torch.arange(n) ^ 1
    for name in ("orn", "both"):
        order[indices[name]] = swap
    state = torch.cat(list(rows.values()))
    delays = {}
    for i, code in enumerate(stream[ACTIVE:], 1):
        state, action, dn, err = measure_step(p, code[order.flatten()], state)
        peak_error = max(peak_error, err)
        for value in (state, action, dn):
            x = value.view(len(rows), n, -1)
            for k in ("sham", "restored"):
                torch.testing.assert_close(x[indices[k]], x[0], rtol=0, atol=0)
            torch.testing.assert_close(x[indices["both"]], x[0][swap], rtol=0, atol=0)
        if i in DELAY:
            voltage[i] = potential(
                state[:n], state.view(len(rows), n, -1)[indices["central"]], masks
            )
            x = action.view(len(rows), n, 2)
            effects = x - x[:1]
            dn_change = (dn.view(len(rows), n, -1) - dn[:n]).abs().amax(dim=-1)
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


def reversal(start, end):
    if min(abs(start), abs(end)) <= 1e-5:
        return "small"
    return "reversed" if start * end < 0 else "same"


def level_outcomes(result):
    for delay in result["history"].values():
        for i, (_, _, bg) in enumerate(LEVELS):
            if bg == 0:
                for row in (2 * i, 2 * i + 1):
                    for field in ("action", "dn_abs_max"):
                        np.testing.assert_array_equal(
                            delay["orn"][field][row], delay["reference"][field][row]
                        )
                        np.testing.assert_array_equal(
                            delay["central"][field][row], delay["both"][field][row]
                        )
    outcome = []
    for i, last in enumerate(result["active_last"]):
        # Low recipient with both histories replaced by high, minus low.
        end = result["history"][40]["both"]["action"][2 * i + 1][0]
        outcome.append(reversal(last[0], end))
    return outcome


@torch.no_grad()
def study(models, levels=False):
    results = {}
    for seed in range(1, 6):
        circuit = load_circuit(models, REGISTRY, "VO2", seed)
        p = circuit.policy
        before = fingerprint(p.state_dict())
        p.refresh_rest_state(full=True)
        g = p.graph
        masks = control_masks(g.type_names[g.type_index], g.sign)
        if levels:
            masks = {"speed_DN": masks["speed_DN"]}
        stream = codes(p, levels)
        if seed == 1:
            digest = fingerprint({"code": stream})
            controls = {k: g.node_ids[m].tolist() for k, m in masks.items()}
        if fingerprint({"code": stream}) != digest:
            raise ValueError("sensory code changed across seeds")
        result = response(p, stream, masks)
        if levels:
            result["speed_at_2s"] = level_outcomes(result)
        if fingerprint(p.state_dict()) != before:
            raise ValueError("policy changed during study")
        results[seed] = {"sha256sums": circuit.parent_digest, "weights": before, **result}
        print(
            seed,
            result.get("speed_at_2s", result["active_peak_abs"]),
            result["decode_error"],
            flush=True,
        )
    return {
        "graph": GRAPH,
        "code_sha256": digest,
        "pairs": LEVELS if levels else PAIRS,
        "cells": controls,
        "seeds": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--levels", action="store_true", help="Run the registered concentration study"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ScipyInference():
        print(write_new(args.out, study(args.models, args.levels)))
