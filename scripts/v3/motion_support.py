"""A-3 support and within-episode sensitivity checks. Never re-score a widened match."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.v3.circuit_io import write_new
from scripts.v3.dn_motion import CHECKS
from scripts.v3.motion_archive import CASES, EVIDENCE, PAST, Study
from scripts.v3.motion_probe import DEADBAND, LABELS, TOLERANCE, predict, r2_stats, regions
from scripts.v3.step2_report import require


def support(x, mask, label):
    """Count every possible partner under the same calipers, without choosing an effect."""
    positive = np.flatnonzero(mask & (x[label] >= DEADBAND))
    negative = np.flatnonzero(mask & (x[label] <= -DEADBAND))
    coords = np.column_stack([x["d"], x["b"], x["odor"][:, :2]])
    d = x["odor"][:, 2]
    seed = x["seed"]
    # Iterate over the less frequent sign. No flow of rates or actions to the search.
    seen_up, seen_down, same = set(), set(), set()
    n = 0
    swap = len(positive) < len(negative)
    left, right = (positive, negative) if swap else (negative, positive)
    for j in left:
        possible = (d[right] == d[j]) & (
            (seed[right] != seed[j]) | (np.abs(x["tick"][right] - x["tick"][j]) > max(PAST))
        )
        candidates = right[possible]
        cost = np.abs(coords[candidates] - coords[j]) / TOLERANCE
        partners = candidates[(cost <= 1 + 1e-12).all(axis=1)]
        if not len(partners):
            continue
        n += len(partners)
        if seed[j] in seed[partners]:
            same.add(seed[j])
        a, b = (seen_up, seen_down) if swap else (seen_down, seen_up)
        a.add(j)
        b.update(partners)
    up = set(seed[list(seen_up)])
    down = set(seed[list(seen_down)])
    # An episode can cover both roles only in a legal self-pair. This is an upper bound.
    maximum = min(len(up), len(down), (len(up | down) + len(same)) // 2)
    return dict(
        positive=len(positive),
        negative=len(negative),
        edges=n,
        positive_points=len(seen_up),
        negative_points=len(seen_down),
        positive_episodes=len(up),
        negative_episodes=len(down),
        same_episodes=len(same),
        upper=maximum,
    )


def centered(x, pred, mask, label):
    """Demean within a trajectory *after* prediction. Do not leak means into the fit."""
    result = {k: v.copy() for k, v in pred.items()}
    data = {**x, label: x[label].copy()}
    eligible = mask.copy()
    _, ix = np.unique(np.column_stack([x["motion"], x["seed"]]), axis=0, return_inverse=True)
    for i in np.unique(ix[mask]):
        sub = np.flatnonzero(mask & (ix == i))
        if len(sub) < 2:
            eligible[sub] = False
            continue
        data[label][sub] -= np.mean(data[label][sub])
        for values in result.values():
            values[sub] -= values[sub].mean(axis=0)
    return data, result, eligible


def sensitivity(x, pred, label, mask, band):
    j = LABELS.index(label)
    result = {}
    for m, name in enumerate(("curved", "wander")):
        subset = mask & (x["motion"] == m)
        result[name] = r2_stats(x, subset, pred, j)
        if band != "all":
            result[name]["availability"] = support(x, subset, label)
    d, y, keep = centered(x, pred, mask, label)
    result["within"] = r2_stats(d, keep, y, j)
    return result


def analyze(study):
    with study.archive("a3") as z:
        sm = study.summary(z, "a3")
        pools, _ = study.closed(z, "a3", sm)
    out = {}
    for world, offset in CHECKS:
        for case in CASES:
            x = pools[world, case, offset]
            pred = predict(pools[world, case, 1000], x, study.motor)
            out[f"{world}-{offset}-{case}"] = {
                label: {
                    band: sensitivity(x, pred, label, mask, band)
                    for band, mask in regions(x["d"]).items()
                }
                for label in LABELS
            }
    return dict(
        registration="57a053f",
        evidence=EVIDENCE,
        archive=study.models["a3"]["archive"],
        arm="a3",
        checks=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(args.root.resolve() not in args.out.resolve().parents, "do not write to source")
    torch.set_num_threads(1)
    print("SUPPORT", write_new(args.out, analyze(Study(args.root))))
