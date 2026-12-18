"""Training-only head-to-head selection of one immutable connectome.

Candidate coordinates and all episode outcomes stay on the training side.
The scoring rule is never called by the actor or the development evaluator.
"""

from __future__ import annotations

import numpy as np

from .direct_search import HORIZON, POP, N, validate_rows

START = 42000
STEPS = 64
SAVES = (20, 40, STEPS)
ALGORITHM = "calibrated-episode-search-v1"


def plan(t):
    if type(t) is not int or not 1 <= t <= STEPS:
        raise ValueError("unregistered collection")
    return "wind" if t % 4 else "v1compat", START + (t - 1) * N


def interval(rows, mask):
    """Paired event contrasts over the same live, first-episode roster."""
    subset = rows[:, mask]
    if subset.shape[1] < 2:
        raise ValueError("missing motion stratum")
    hits = subset[:, :, 1]
    c = (subset[:, :, 2] > 0).astype(np.int32)
    y = subset[:, :, 3].astype(np.int32)
    gain = y - y[:1]
    delta = c - c[:1]
    scale = len(mask.nonzero()[0])

    # Integer sufficient statistics make the selection reproducible on ARM and CUDA hosts.
    def frac(x):
        return x.sum(1).astype(np.float64) / scale

    def stderr(x):
        return np.sqrt(np.maximum(0.0, frac(x * x) - frac(x) ** 2) / (scale - 1))

    return dict(
        n=scale,
        success=y.sum(1),
        contacts=c.sum(1),
        rescue=(gain > 0).sum(1),
        lost=(gain < 0).sum(1),
        dy=frac(gain),
        dc=frac(delta),
        se=stderr(gain),
        dt=frac(hits.astype(np.int64) - hits[:1]) / HORIZON,
    )


def describe(rows, motion):
    if rows.ndim != 3 or rows.shape[0] != POP or rows.shape[1] != len(motion) or rows.shape[1] % N:
        raise ValueError("invalid roster")
    index = np.arange(len(motion)) % N
    masks = dict(
        hidden=index < 40,
        curved=(index < 40) & (motion == 0),
        wander=(index < 40) & (motion == 1),
        normal=(index >= 40) & (index < 48),
        noise=(index >= 48) & (index < 60),
        other=index >= 60,
        visible=index >= 40,
    )
    return {name: interval(rows, keep) for name, keep in masks.items()}


def objective(w, p):
    """Lower is worse. Extra collision reductions cannot substitute for success."""
    h = w["hidden"]
    motion = (w["curved"], w["wander"])
    # Secondary contributions are capped. All penalty cutoffs below apply
    # to *collection* contrasts only and cannot change any evaluation gate.
    benefit = h["dy"] - 0.5 * h["se"] - 0.08 * h["lost"] / h["n"] + 0.05 * h["dt"]
    benefit += 0.10 * np.clip(p["hidden"]["dy"], -0.05, 0.05)

    def pos(x):
        return np.maximum(x, 0.0)

    contact = pos(h["dc"]) + 0.30 * pos(np.maximum.reduce([u["dc"] for u in motion]) - 0.01)
    performance = 0.35 * pos(-np.minimum.reduce([u["dy"] for u in motion]) - 0.01)
    visible = np.maximum.reduce([-v[s]["dy"] for v in (w, p) for s in ("normal", "noise")])
    preservation = 1.25 * pos(visible - 0.01)
    total = w["visible"]["n"] + p["visible"]["n"]
    ncontact = sum(v["visible"]["contacts"] for v in (w, p))
    preservation += 1.25 * pos((ncontact - ncontact[0]) / total - 0.005)
    return benefit - contact - performance - preservation


def compare(entries):
    n = len(entries)
    if n not in SAVES:
        raise ValueError("unregistered decision boundary")
    groups = {"wind": [], "v1compat": []}
    for t, entry in enumerate(entries, 1):
        world, offset = plan(t)
        if (entry["step"], entry["world"], entry["offset"]) != (t, world, offset):
            raise ValueError("collection order or seed changed")
        motion = entry["motion"]
        rows = entry["rows"]
        validate_rows(motion, rows)
        groups[world].append((motion, rows))
    results = {}
    for key, pairs in groups.items():
        motion, rows = zip(*pairs, strict=True)
        results[key] = describe(np.concatenate(rows, axis=1), np.concatenate(motion))
    score = objective(results["wind"], results["v1compat"]).round(10)
    if not np.isfinite(score).all() or score[0] != 0:
        raise ValueError("invalid objective")
    # Slot zero is an unmodified matched reference. Choose exactly one new
    # candidate, even on an unsuccessful attempt. The final gates decide.
    winner = 1 + int(np.argmax(score[1:]))
    return dict(
        step=n,
        winner=winner,
        scores=score.tolist(),
        comparisons={
            k: {
                name: {
                    metric: value.round(10).tolist() if isinstance(value, np.ndarray) else value
                    for metric, value in stats.items()
                }
                for name, stats in data.items()
            }
            for k, data in results.items()
        },
    )
