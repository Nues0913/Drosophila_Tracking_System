"""Factorial history perturbations on the already identified A-3 post-odor windows."""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint
from flytrack_v3.lesions import cells

from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.odor_timing import START
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import load_a3
from scripts.v3.temporal_memory import mirror, verify
from scripts.v3.temporal_order import integrate
from scripts.v3.temporal_probe import REPS, SEED, interval
from scripts.v3.temporal_rollout import OFFSETS, N
from scripts.v3.temporal_transfer import load_packet
from scripts.v3.temporal_trial import load_treatment

FACTORS = ("history", "tail", "wind")


def intervention(x, mask):
    require(x.shape[0] == 20 and mask in range(8), "invalid exchange")
    y = x.clone()
    if mask & 1:
        y[:10] = mirror(y[:10], "odor")
    if mask & 2:
        y[10:] = mirror(y[10:], "odor")
    if mask & 4:
        y = mirror(y, "wind")
    return y


def attenuation(p, states):
    """Descriptive localization prompted by near-zero history effects in D3 c4."""
    stages = (
        "ORN_DM1",
        "ORN_VA2",
        "VA2_adPN",
        "CB1145",
        "SAD077",
        "DNa01",
        "DNa02",
        "DNa03",
        "DNb05",
        "DNp09",
    )
    a, b = states
    out = {}
    for name, (x, y) in zip(("cue", "endpoint"), zip(a, b, strict=True), strict=True):
        difference = (p.core.rates(x) - p.core.rates(y)).abs()
        for label in stages:
            ids = cells(p.graph, label)
            out[name + "_" + label] = difference[:, ids].mean(1).numpy()
    return out


def effects(y):
    """Mean natural minus exchanged, conditional on all four settings of the other factors."""
    require(y.shape[-1] == 8, "incomplete exchange")
    out = {}
    for i, name in enumerate(FACTORS):
        bit = 1 << i
        natural = np.array([m for m in range(8) if not m & bit])
        out[name] = (y[..., natural] - y[..., natural + bit]).mean(-1)
        out[name + "_alone"] = y[..., 0] - y[..., bit]
    return out


def repeated(rows, ids):
    """Return one row per episode even when windows overlap."""
    order = np.unique(ids)
    return np.array([np.mean(rows[ids == ep], axis=0) for ep in order])


def summary(output, sign, side, ids, raw):
    y = output[..., 1]
    signed = y * sign[:, None]
    stats = effects(signed)
    stats.update(
        angular=signed[:, 0],
        left_right=0.5 + 0.5 * np.sign(y[:, 0] * side),
        raw_current=0.5 + 0.5 * np.sign((raw[:, 0] - raw[:, 1]) * side),
        raw_prior=0.5 + 0.5 * np.sign(sign * side),
        speed=output[:, 0, 0],
    )
    return {k: repeated(v, ids) for k, v in stats.items()}


def examine(values):
    size = len(next(iter(values.values())))
    plan = np.random.default_rng(SEED).integers(size, size=(REPS, size))
    return {
        k: dict(value=float(v.mean()), interval=interval(v[plan].mean(1)))
        for k, v in values.items()
    }


def reset_points(p, code, times, lanes):
    """Time i sees state v_i before its input. Only store the required paired starts."""
    state = p.initial_central_state(N, "cpu")
    starts = torch.empty((len(times), state.shape[1]), dtype=state.dtype)
    intact = torch.empty((len(times), 12))
    begin = times - 19
    require((begin >= START).all(), "incomplete exposure")
    for t, x in enumerate(code[: times.max() + 1]):
        need = np.flatnonzero(begin == t)
        if len(need):
            starts[need] = state[lanes[need]]
        result = p.forward_code(x, state)
        state = result.central_state
        done = np.flatnonzero(times == t)
        if len(done):
            y = torch.cat((result.dist.mode(), result.aux["dn_rates"]), 1)
            intact[done] = y[lanes[done]]
    return starts, intact.numpy()


@torch.no_grad()
def run(wave, source, gate, trial, out):
    torch.set_num_threads(1)
    rows = read(gate)["records"]["collect"]
    population = len(set(x["id"] for x in rows))
    require((len(rows), population) == (71, 37), "wrong Wind collect exposure")
    base = load_a3(wave)
    actors = dict(a3=base, tau=load_treatment(wave, trial))
    for p in actors.values():
        p.refresh_rest_state(full=True)
    dsets = []
    errors = {}
    for motion in OFFSETS["collect"]:
        d, note, _ = load_packet(source, "wind", "collect", motion, base)
        selected = [x for x in rows if x["id"].startswith(motion + "-")]
        idx = {j: k for k, j in enumerate(d["seed"])}
        episode = np.array([int(x["id"].split("-")[-1]) for x in selected])
        lanes = np.array([idx[s] for s in episode])
        times = START + np.array([x["t"] for x in selected])
        sign = np.array([x["sign"] for x in selected])
        side = np.array([x["side"] for x in selected])
        require(
            np.array_equal(side, np.sign(d["kinematics"][times, lanes, 1])), "wrong bearing labels"
        )
        path = source / "wind" / "collect" / (motion + ".npz")
        with np.load(path, allow_pickle=False) as z:
            code = torch.from_numpy(z["code"])
        frames = code[times[None, :] + np.arange(-19, 1)[:, None], lanes[None, :]]
        require(torch.equal(frames[-1], code[times, lanes]), "endpoint drift")
        row = dict(
            episode=episode, sign=sign, side=side, time=times, raw=d["raw_odor"][times, lanes]
        )
        evidence = errors[motion] = dict(source=note["digest"])
        for model, p in actors.items():
            before = frozen_fingerprint(p), fingerprint(changes(p))
            v, baseline = reset_points(p, code, times, lanes)
            if model == "a3":
                expected = np.column_stack((d["action"][times, lanes], d["dn"][times, lanes]))
                evidence["native"] = verify(baseline, expected)
            responses = []
            states = []
            for mask in range(8):
                segment = intervention(frames, mask)
                early, _ = integrate(p, segment[:10], v)
                end, act = integrate(p, segment[10:], early)
                if mask in (0, 1):
                    states.append((early, end))
                responses.append(act.numpy())
            for label, diff in attenuation(p, states).items():
                row[model + "_" + label] = diff
            evidence[model] = verify(responses[0], baseline)
            evidence[model + "_restored"] = verify(integrate(p, frames, v)[1].numpy(), baseline)
            row[model] = np.stack(responses, 1).astype(float)
            require(
                np.isfinite(row[model]).all()
                and before == (frozen_fingerprint(p), fingerprint(changes(p))),
                "altered circuit",
            )
            print(motion, model, len(times), evidence[model], flush=True)
        dsets.append(row)
    full = {k: np.concatenate([v[k] for v in dsets]) for k in dsets[0]}
    analyses = {}
    for k in actors:
        analyses[k] = summary(full[k], full["sign"], full["side"], full["episode"], full["raw"])
    # Different cell types have different rate scales. These are within-type
    # differences, not an information ratio between stages.
    for k in actors:
        for label, v in full.items():
            if label.startswith(k + "_"):
                analyses[k][label[len(k) + 1 :]] = repeated(v, full["episode"])
        x = abs(full[k][:, 0, 1] - full[k][:, 1, 1])
        analyses[k]["absolute_history_alone"] = repeated(x, full["episode"])
        analyses[k]["history_above_tolerance"] = repeated((x > 2e-5).astype(float), full["episode"])
    analyses["delta"] = {k: analyses["tau"][k] - y for k, y in analyses["a3"].items()}
    out.mkdir(parents=True, exist_ok=False)
    receipt = write_file(out / "responses.npz", lambda f: np.savez_compressed(f, **full))
    write_new(
        out / "summary.json",
        dict(
            n=population,
            windows=len(rows),
            records=receipt,
            gate=file_sha256(gate),
            checks=errors,
            statistics={k: examine(v) for k, v in analyses.items()},
        ),
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("wave", "source", "gate", "trial", "out"):
        args.add_argument(name, type=Path)
    a = args.parse_args()
    run(a.wave, a.source, a.gate, a.trial, a.out)
