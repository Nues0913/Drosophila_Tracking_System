"""Offline D3 diagnostics for directional evidence and acceleration-limited recovery.

The observation calculations never receive a bearing, distance, target velocity or
motion class. The remaining functions score fixed trajectories. Neither the actor
nor any deployment package imports this module.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DETECT = 1.0e-3
DT = 0.05
WIND = 0.50
ANGLE = np.pi / 4
BASELINE = 0.12
DIFFUSION = 0.025
EFFECTIVE = DIFFUSION + 0.015
TARGET_LIMIT = 0.20
MARGIN = BASELINE * TARGET_LIMIT / (2 * EFFECTIVE)
TURN_BAND = 2.0e-4
OFFSETS = (0, 5, 10, 20, 40, 80)


@dataclass(frozen=True)
class Evidence:
    available: np.ndarray
    odor: np.ndarray
    wind: np.ndarray
    score: np.ndarray
    narrow: np.ndarray
    finite: np.ndarray
    recovered: np.ndarray
    stable: np.ndarray

    @property
    def selected(self) -> np.ndarray:
        return self.available & (np.abs(self.score) > MARGIN)


def finite_direction(log_ratio, upwind, *, width=0.10, lifetime=20.0):
    """Direction outside the finite-width ideal model's inconclusive interval."""
    if not (np.isfinite([width, lifetime]).all() and width >= 0 and lifetime > 0):
        raise ValueError("invalid plume assumptions")
    log_ratio = np.asarray(log_ratio, dtype=np.float64)
    upwind = np.asarray(upwind, dtype=np.float64)
    if not (np.isfinite(log_ratio).all() and np.isfinite(upwind).all()):
        raise ValueError("nonfinite directional evidence")
    const = BASELINE * lifetime / (width**2 + 2 * EFFECTIVE * lifetime)
    lower = const * np.minimum(0.0, -upwind - TARGET_LIMIT)
    upper = const * np.maximum(0.0, -upwind + TARGET_LIMIT)
    return (log_ratio > upper).astype(np.int8) - (log_ratio < lower).astype(np.int8)


def recover_ratio(code):
    """Invert the left/right odds ratio in the better conditioned shared-K channel."""
    r = np.asarray(code[..., 288:292], dtype=np.float64).reshape(*code.shape[:-1], 2, 2)
    if not (np.isfinite(r).all() and (r >= 0.0).all() and (r <= 1.0).all()):
        raise ValueError("invalid Hill response")
    margins = np.minimum(r, 1 - r).min(axis=-2)
    channel = np.argmax(margins, axis=-1)
    p = np.clip(r, 1.0e-15, 1 - 1.0e-15)
    logits = 0.5 * (np.log(p) - np.log1p(-p))
    delta = logits[..., 0, :] - logits[..., 1, :]
    result = np.take_along_axis(delta, channel[..., None], axis=-1)[..., 0]
    return result, margins.max(-1) >= 1.0e-6


def observed(raw_odor, code) -> Evidence:
    """Raw concentration decides detection, independently of Hill adaptation."""
    raw = np.asarray(raw_odor, dtype=np.float64)
    code = np.asarray(code)
    if (
        code.ndim < 1
        or code.shape[-1] != 298
        or raw.shape != (*code.shape[:-1], 2)
        or not np.isfinite(raw).all()
        or (raw < 0).any()
        or not np.isfinite(code[..., 288:]).all()
    ):
        raise ValueError("invalid sensory input")
    valid = (code[..., 296] > 0.5) & (code[..., 297] > 0.5)
    available = valid & (raw.max(-1) > DETECT)
    log_odor = np.log(np.maximum(raw, 1.0e-30))
    ratio = log_odor[..., 0] - log_odor[..., 1]
    wind = code[..., 292].astype(np.float64) - code[..., 293].astype(np.float64)
    upwind = wind * WIND / (2 * np.sin(ANGLE))
    drift = upwind * BASELINE / (2 * EFFECTIVE)
    decoded, stable = recover_ratio(code)

    def mask(x):
        return np.where(available, x, 0.0)

    return Evidence(
        available,
        mask(ratio),
        mask(upwind),
        mask(ratio + drift),
        mask(ratio + upwind * BASELINE / (2 * DIFFUSION)),
        mask(finite_direction(ratio, upwind)),
        np.where(available & stable, decoded + drift, 0.0),
        available & stable,
    )


def sign_counts(values, bearing, mask):
    """Give each episode equal weight within a side, and each side half the weight."""
    values = np.asarray(values)
    bearing = np.asarray(bearing)
    mask = np.asarray(mask)
    if (
        mask.ndim != 2
        or mask.dtype != np.bool_
        or values.shape != mask.shape
        or bearing.shape != mask.shape
        or not np.isfinite(values[mask]).all()
        or not np.isfinite(bearing[mask]).all()
        or (bearing[mask] == 0).any()
    ):
        raise ValueError("invalid angle scoring inputs")
    correct = values * bearing > 0
    side_stats = []
    for side in (1, -1):
        eligible = mask & (bearing * side > 0.0)
        totals = eligible.sum(0)
        present = totals > 0
        successes = (correct & eligible).sum(0)[present]
        rate = float(np.mean(successes / totals[present])) if present.any() else None
        side_stats.append(dict(episodes=int(present.sum()), rate=rate))
    return dict(
        steps=int(mask.sum()),
        episodes=int(mask.any(0).sum()),
        correct=int((mask & correct).sum()),
        tied=int((mask & (values == 0)).sum()),
        by_side=side_stats,
        balanced=(
            float(np.mean([v["rate"] for v in side_stats]))
            if all(v["rate"] is not None for v in side_stats)
            else None
        ),
    )


def displacement(action):
    """Constant unicycle velocity integrated over one 50 ms step."""
    v, w = np.moveaxis(np.asarray(action, dtype=np.float64), -1, 0)
    h = w * DT / 2
    return v * DT * np.sinc(h / np.pi) * np.exp(1j * h), np.exp(2j * h)


def progress_bounds(distance, angle, target_after, previous):
    """Post-hoc bounds on improvement in absolute bearing. No action is returned."""
    d, b, p = np.asarray(distance), np.asarray(angle), np.asarray(target_after)
    last = np.asarray(previous, dtype=np.float64)
    if (
        d.shape != b.shape
        or p.shape != b.shape
        or last.shape != (*b.shape, 2)
        or not all(np.isfinite(x).all() for x in (d, b, p, last))
        or (d < 0.325).any()
        or (np.abs(b) <= np.pi / 4).any()
        or (np.abs(b) >= 5 * np.pi / 6).any()
        or (np.abs(p - d * np.exp(1j * b)) >= 0.01001).any()
        or (last[..., 0] < 0).any()
        or (last[..., 0] > 0.50).any()
        or (np.abs(last[..., 1]) > 1.50).any()
    ):
        raise ValueError("outside verified one-step geometry")
    result = []
    for sign in (-1, 1):
        speed = np.clip(last[..., 0] - sign * DT, 0.0, 0.5)
        turn = np.clip(last[..., 1] + sign * 3.0 * DT * np.sign(b), -1.5, 1.5)
        pos, rot = displacement(np.stack((speed, turn), axis=-1))
        result.append((np.abs(b) - np.abs(np.angle((p - pos) / rot))) / DT)
    return tuple(result)


def history(metadata, data):
    """Reject stale collections and separate raw observations from scoring labels."""
    if metadata["world"] != "wind" or metadata["detect"] != DETECT or metadata["seed"] != 1:
        raise ValueError("wrong training population")
    raw = data["raw_odor"].numpy()
    code = data["code"].numpy()
    e = observed(raw, code)
    bearing = data["kinematics"].numpy()[..., 1]
    case = data["case"].numpy()
    eligible_window = data["occluded"].numpy() & data["live"].numpy() & (case != 3)
    eligible = eligible_window & (np.abs(bearing) > np.pi / 60) & (np.abs(bearing) < 5 * np.pi / 6)
    eligible[:180] = False
    on = eligible & (case == 1)
    if np.any(e.available[eligible] != on[eligible]):
        raise ValueError("raw detector and teacher disagree")
    tilted = np.abs(bearing) > np.pi / 4
    high = e.selected & on
    stable = high & e.stable
    off = eligible & (case == 2)
    stamp = np.arange(len(on))[:, None]
    last = np.maximum.accumulate(np.where((stamp >= 160) & e.available, stamp, -1), axis=0)
    recent = (last >= 0) & (stamp - last <= 80)
    points = []
    for j in range(on.shape[1]):
        window = eligible_window[:, j] & tilted[:, j]
        for t in range(160, 756):
            if not window[t : t + 5].all():
                continue
            if eligible[t, j]:
                evidence = {}
                for lag in OFFSETS:
                    i = t - lag
                    if i >= 160:
                        value = np.sign(e.score[i, j] * bearing[t, j]) if e.selected[i, j] else 0
                        evidence[str(lag)] = int(value)
                points.append(dict(column=j, tick=t, lost=bool(off[t, j]), lead=evidence))
            break
    result = dict(
        collection=metadata["sha256"],
        on=sign_counts(e.score, bearing, on),
        wind=sign_counts(e.wind, bearing, on),
        odor=sign_counts(e.odor, bearing, on),
        narrow=sign_counts(e.narrow, bearing, on),
        teacher=sign_counts(data["teacher"].numpy()[..., 1], bearing, on),
        qualified=sign_counts(e.score, bearing, high),
        finite=sign_counts(e.finite, bearing, on & (e.finite != 0)),
        angle=sign_counts(e.score, bearing, on & tilted),
        angle_qualified=sign_counts(e.score, bearing, high & tilted),
        angle_finite=sign_counts(e.finite, bearing, on & tilted & (e.finite != 0)),
        off_turns=int((off & tilted).sum()),
        recently_detected=int((off & tilted & recent).sum()),
        recovered=int(stable.sum()),
        max_difference=float(abs(e.recovered - e.score)[stable].max(initial=0.0)),
        cutoff_changes=int(((np.abs(e.recovered) > MARGIN) != e.selected)[on & e.stable].sum()),
        events=points,
    )
    return result, dict(
        tilted=tilted & eligible, high=tilted & high, measured=on & tilted, lost=off & tilted
    )


def applied_before(actions, functioning):
    """Reconstruct the D3 collector's action limits, including float32 rounding."""
    a = np.asarray(actions, dtype=np.float32)
    if a.shape != (*functioning.shape, 2) or a.ndim != 3 or not np.isfinite(a).all():
        raise ValueError("invalid trajectory")
    previous = np.zeros_like(a)
    delta = np.array([0.05, 0.15])
    values = np.clip(a, [0.0, -1.5], [0.5, 1.5])
    for t in range(len(a) - 1):
        limited = np.clip(values[t], previous[t] - delta, previous[t] + delta)
        previous[t + 1] = np.where(functioning[t, :, None], limited, 0.0)
    return previous


def bounds_for_recording(clean, meta, data, conditions):
    """Offline kinematics on the autonomous round only, never on a candidate action."""
    import torch

    from scripts.v3.temporal_data import unpack

    if meta["demo"] != 0:
        raise ValueError("requires the autonomous collection")
    with zipfile.ZipFile(clean / "evidence" / "c4wind.zip") as z:
        raw = z.read("c4wind/data.pt")
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("wrong collection digest")
    packets = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if unpack(packets["demonstrated"], 80)[:, 32:52].any():
        raise ValueError("collector took a teacher action")
    y = unpack(packets["original"], 80)[:, 32:52].numpy()
    del packets, raw
    ok = (data["code"].numpy()[..., -4:] > 0.5).any(-1)
    earlier = applied_before(y, ok)
    distance, bearing, closing, outward = np.moveaxis(
        data["kinematics"].numpy().astype(float), -1, 0
    )
    alive = data["live"].numpy()
    err = np.abs(closing + outward - np.cos(bearing) * earlier[..., 0])
    if err[alive].max() >= 2e-5:
        raise ValueError("wrong pre-command speed")
    z = distance * np.exp(1j * bearing)
    move, turn = displacement(earlier[1:])
    target = move + turn * z[1:]
    both = alive[1:] & alive[:-1]
    travel = abs(target - z[:-1])
    if travel[both].max() >= 0.01001:
        raise ValueError("inconsistent target path")
    report = dict(radial_error=float(err[alive].max()), target_shift=float(travel[both].max()))
    for key, mask in conditions.items():
        selected = mask[:-1] & both
        if not ok[:-1][selected].all():
            raise ValueError("invalid sensor frame")
        d = distance[:-1][selected]
        b = bearing[:-1][selected]
        last = earlier[:-1][selected].astype(float)
        after = target[selected]
        worst, best = progress_bounds(d, b, after, last)
        original = (np.abs(b) - np.abs(bearing[1:][selected])) / DT
        w = np.clip(last[:, 1] + 0.15 * np.sign(b), -1.5, 1.5)
        velocity = earlier[1:, :, 0][selected]
        moved, rotate = displacement(np.stack([velocity, w], axis=-1))
        fixed = (np.abs(b) - np.abs(np.angle((after - moved) / rotate))) / DT
        if np.any(np.minimum(best - fixed, np.minimum(best - original, original - worst)) < -1e-6):
            raise ValueError("inconsistent angular bounds")
        report[key] = dict(
            steps=len(b),
            original=int((original > TURN_BAND).sum()),
            keep_speed=int((fixed > TURN_BAND).sum()),
            possible=int((best > TURN_BAND).sum()),
            unresolved=int((np.abs(best) <= TURN_BAND).sum()),
            increasing=int((best < -TURN_BAND).sum()),
        )
    return report


def study(clean):
    from scripts.v3.temporal_data import source

    results = {}
    times = []
    for fold in (1, 2, 3, 4):
        meta, data = source(clean, f"c{fold}wind", stop=1200)
        report, conditions = history(meta, data)
        results[str(fold)] = report
        times.extend(report["events"])
        if fold == 4:
            results["limits"] = bounds_for_recording(clean, meta, data, conditions)
        del data
    events = {}
    for lag in OFFSETS:
        sample = [e["lead"][str(lag)] for e in times if str(lag) in e["lead"]]
        events[str(lag)] = dict(
            n=len(sample),
            correct=sample.count(1),
            wrong=sample.count(-1),
            unavailable=sample.count(0),
        )
    results["early"] = events
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--clean", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    summary = study(args.clean)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(summary, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
    print("Confirmed D3 training records", summary["limits"]["high"])
