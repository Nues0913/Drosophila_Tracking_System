"""Audit a short, observable lateralized odor history without fitting a policy."""

import argparse
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts.v3.circuit_io import read, write_new
from scripts.v3.odor_timing import START, STOP
from scripts.v3.step2_report import require, sealed_read, verify_receipt
from scripts.v3.temporal_data import load_a3
from scripts.v3.temporal_events import ARCHIVES, is_case
from scripts.v3.temporal_probe import REPS, SEED, interval
from scripts.v3.temporal_transfer import load_packet
from scripts.v3.wave2_eval import PANELS


def eligible(odor, valid, live, lag=10, stride=5):
    """Return cue end, scoring index, row and cue sign. No future survival needed."""
    require(
        odor.ndim == 3
        and odor.shape[:2] == valid.shape == live.shape
        and odor.shape[-1] == 2
        and np.isfinite(odor).all()
        and lag in range(1, 21)
        and stride in (1, 5),
        "invalid cue recording",
    )
    present = odor.max(2) > 1e-3
    actual = odor.astype(float)
    contrast = (actual[..., 0] - actual[..., 1]) / actual.sum(2).clip(min=1e-12)
    tick = np.arange(0, len(odor) - 9 - lag, stride)
    window = tick[:, None] + np.arange(10)
    step = tick + 9 + lag
    good = valid & live
    x = contrast[window]
    mean = x.mean(1)
    sign = np.sign(mean)
    ok = (good & present)[window].all(1) & (abs(mean) >= 0.02)
    ok &= (sign[:, None, :] * x[:, -3:] > 0).all(1)
    ok &= (good & ~present)[step]
    i, j = np.nonzero(ok)
    return tick[i] + 9, step[i], j, sign[i, j]


def classify(d, *, lag=10, stride=5):
    end, i, j, s = eligible(d["odor"], d["valid"], d["live"], lag=lag, stride=stride)
    angle = d["b"][i, j]
    motor = d["turn"][i, j]
    return [
        dict(
            id=d["id"][k],
            t=int(t),
            cue=int(c),
            sign=int(prior),
            side=int(np.sign(b)),
            off=bool(abs(b) > np.pi / 4),
            history=float(0.5 + 0.5 * np.sign(prior * b)),
            action=float(0.5 + 0.5 * np.sign(w * b)),
            moving=bool(abs(w) > 1e-6),
        )
        for k, t, c, prior, b, w in zip(j, i, end, s, angle, motor, strict=True)
    ]


def summarize(rows):
    by = defaultdict(list)
    for row in rows:
        by[row["id"]].append(row)
    sides = {}
    for s in (-1, 1):
        subset = [[r for r in group if r["side"] == s] for group in by.values()]
        values = [
            np.mean([[r["history"], r["action"]] for r in seq], axis=0) for seq in subset if seq
        ]
        sides[str(s)] = dict(n=len(values), mean=np.mean(values, 0).tolist() if values else None)
    result = dict(episodes=len(by), steps=len(rows), sides=sides, passes=False)
    if not rows:
        return result
    both = np.array(
        [np.mean([[r["history"], r["action"]] for r in seq], axis=0) for seq in by.values()]
    )
    diff = both[:, 0] - both[:, 1]
    plan = np.random.default_rng(SEED).integers(len(diff), size=(REPS, len(diff)))
    bounds = interval(diff[plan].mean(1))
    balanced = None
    support = min(x["n"] for x in sides.values())
    if support:
        balanced = np.mean([x["mean"] for x in sides.values()], axis=0).tolist()
    history, motor = both.mean(0).tolist()
    result.update(
        history=history,
        action=motor,
        delta=float(diff.mean()),
        interval=bounds,
        balanced=balanced,
        passes=len(by) >= 12 and support >= 4 and history >= 0.65 and bounds[0] > 0,
    )
    return result


def coverage(rows, events, wide):
    consider = {k: x for k, x in events.items() if is_case(x)}
    seen = set()
    reached = set()
    helpful = set()
    harmful = set()
    for row in rows:
        key = row["id"]
        if key not in consider:
            continue
        event = consider[key]
        t = row["t"]
        seen.add(key)
        if (
            not event["first"]["confirm"] - 20 * int(wide)
            <= t
            <= event["base"]["range_bin"] - (1 if wide else 10)
        ):
            continue
        if not wide and not row["off"]:
            continue
        reached.add(key)
        if row["history"] == 1 and row["action"] < 1:
            helpful.add(key)
        if row["history"] < 1 and row["action"] == 1:
            harmful.add(key)
    return dict(
        opportunity=len(consider),
        ever=len(seen),
        timely=len(reached),
        helpful=len(helpful),
        harmful=len(harmful),
        overlap=len(helpful & harmful),
    )


def measure(blocks, events=None):
    fixed = []
    strict = []
    broad = []
    for d in blocks:
        fixed.extend(classify(d))
        if events is not None:
            for lag in range(1, 21):
                rows = classify(d, lag=lag, stride=1)
                broad.extend(rows)
                if lag == 10:
                    strict.extend(rows)
    result = dict(all=summarize(fixed), off=summarize([x for x in fixed if x["off"]]))
    if events is not None:
        require(set(k for b in blocks for k in b["id"]) == set(events), "events or trials missing")
        result.update(strict=coverage(strict, events, False), wide=coverage(broad, events, True))
    return result, fixed


def historical(wave, events):
    path, receipt = verify_receipt(wave, "a3-eval")
    require(receipt["sha256"] == ARCHIVES["a3"], "unexpected A-3 evaluation")
    prior = read(events / "a3.json")
    results = {}
    recordings = {}
    with zipfile.ZipFile(path) as z:
        for offset, panel in PANELS.items():
            groups = defaultdict(list)
            for world, motion in panel:
                prefix = f"{offset}-{world}-{motion}/"
                entries = list(
                    map(json.loads, sealed_read(z, receipt, prefix + "episodes.jsonl").splitlines())
                )
                idx = [i for i, r in enumerate(entries) if r["scenario"] == "occlusion"]
                require(len(idx) == 64, "wrong number of trials")
                t = torch.load(
                    io.BytesIO(sealed_read(z, receipt, prefix + "trace.pt")),
                    map_location="cpu",
                    weights_only=True,
                )
                odor = np.load(
                    io.BytesIO(sealed_read(z, receipt, prefix + "odor.npy")), allow_pickle=False
                )

                def view(x, inds=idx):
                    return np.swapaxes(np.asarray(x)[inds, START:STOP], 0, 1)

                groups[f"{offset}-{world}"].append(
                    dict(
                        id=[f"{motion}-{entries[i]['episode_seed']}" for i in idx],
                        odor=view(odor),
                        valid=view(t["valid"])[..., 2] > 0.5,
                        live=view(t["live"]),
                        b=view(t["bearing"]),
                        turn=view(t["command"])[..., 1],
                    )
                )
            for cell, items in groups.items():
                results[cell], recordings[cell] = measure(items, prior[cell])
                print(cell, results[cell]["strict"], results[cell]["wide"], flush=True)
    return results, recordings


def trajectory_components(p, d):
    """Decompose native steering around the same fades. No new fit or direction target."""
    _, now, j, side = eligible(
        d["raw_odor"][START:STOP], d["sensor"][START:STOP, :, 8] > 0.5, d["live"][START:STOP]
    )
    if not len(now):
        return {}
    # Relative to the last strong odor sample, then 250 and 500 ms later.
    t = now[:, None] + START + np.array([-10, -5, 0])
    lane = j[:, None]
    history = side[:, None]
    r = p.readout
    norm = (d["dn"][t, lane].astype(float) - r.rate_mean.numpy()) / r.rate_scale.numpy()
    contributions = (norm @ r.steer_means.numpy().astype(float)) * r.steer_weight.numpy()
    linear = contributions.sum(-1) + float(r.turn_bias)
    w = d["action"][t, lane, 1].astype(float)
    require(
        np.max(abs(w - p.contract.omega_max * np.tanh(linear))) <= 2e-5, "turn decomposition error"
    )
    code = d["sensor"][t, lane].astype(float)
    arrays = {n: history * contributions[..., i] for i, n in enumerate(r.steer_types)}
    arrays.update(
        bias=history * np.full_like(w, float(r.turn_bias)),
        latent=history * linear,
        turn=history * w,
        antenna_match=0.5 + 0.5 * np.sign(history * (code[..., 4] - code[..., 5])),
        orn_0_match=0.5 + 0.5 * np.sign(history * (code[..., 0] - code[..., 2])),
        orn_1_match=0.5 + 0.5 * np.sign(history * (code[..., 1] - code[..., 3])),
        toward_goal=0.5 + 0.5 * np.sign(w * d["kinematics"][t, lane, 1]),
    )
    return {
        str(d["seed"][k]): {label: v[j == k].mean(0).tolist() for label, v in arrays.items()}
        for k in np.unique(j)
    }


def autonomous(wave, folder, world):
    p = load_a3(wave)
    results = {}
    records = {}
    for split in ("collect", "mechanism"):
        blocks = []
        parts = {}
        for motion in ("curved", "wander"):
            d, _, _ = load_packet(folder, world, split, motion, p)
            parts.update(trajectory_components(p, d))
            blocks.append(
                dict(
                    id=[f"{motion}-{k}" for k in d["seed"]],
                    odor=d["raw_odor"][START:STOP],
                    valid=d["sensor"][START:STOP, :, 8] > 0.5,
                    live=d["live"][START:STOP],
                    b=d["kinematics"][START:STOP, :, 1],
                    turn=d["action"][START:STOP, :, 1],
                )
            )
        results[split], records[split] = measure(blocks)
        require(len(parts) == results[split]["all"]["episodes"], "unpaired attribution")
        results[split]["components"] = {
            k: np.mean([v[k] for v in parts.values()], 0).tolist()
            for k in next(iter(parts.values()), {})
        }
        print(world, split, results[split]["all"], flush=True)
    return results, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--world", choices=("wind", "puff"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.world is None:
        result, rows = historical(args.wave, args.source)
    else:
        result, rows = autonomous(args.wave, args.source, args.world)
    write_new(args.out, dict(results=result, records=rows))
