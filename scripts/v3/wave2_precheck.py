"""Describe how an observation-only score separates two geometric contexts on D3.

The evaluator reads kinematics only after the observation masks have been made.
No predictor is fitted or saved. The PPO program does not import this evaluator.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.ppo_wave2 import recent_odor, tails, turn_events

from scripts.v3.circuit_io import read, write_new


def auc(positive, negative):
    if not len(positive) or not len(negative):
        return None
    ordered = negative.contiguous().sort().values
    ranks = torch.searchsorted(ordered, positive.contiguous()) + torch.searchsorted(
        ordered, positive.contiguous(), right=True
    )
    return float(ranks.double().mean() / (2 * len(negative)))


def geometry(score, eligible, weak, strong, kinematics):
    if kinematics.shape != (*score.shape, 4):
        raise ValueError("invalid geometry")
    d, b, closing, outward = kinematics.unbind(-1)
    front = eligible & (b.abs() <= math.pi / 4)
    near = front & (d <= 0.65) & (closing > 0.05)
    far = front & (d > 1.2) & (d <= 2) & (outward > 0)

    def desc(m):
        n = m.sum(0)
        means = (score * m).sum(0) / n.clamp_min(1)
        return dict(
            steps=int(n.sum()),
            episodes=int((n > 0).sum()),
            strong=int((strong & m).sum()),
            weak=int((weak & m).sum()),
            mean=float(means[n > 0].mean()) if (n > 0).any() else None,
        ), means[n > 0]

    n, positive = desc(near)
    f, negative = desc(far)
    return dict(
        near=n, far=f, step_auc=auc(score[near], score[far]), episode_auc=auc(positive, negative)
    )


def inspect(folder, world):
    meta = read(folder / "manifest.json")
    src = folder / "data.pt"
    if (
        meta["split"] != "collect"
        or meta["world"] != world
        or meta["world_version"] != "v3-world-1"
        or meta["frozen_version"] != "v3-frozen-2"
        or meta["demo"] != 0
        or file_sha256(src) != meta["sha256"]
        or meta["steps"] != 1200
    ):
        raise ValueError("not the final clean on-policy collection")
    data = torch.load(src, map_location="cpu", weights_only=True)
    n = len(meta["episodes"])

    def series(key):
        x = data[key]
        return x.unflatten(0, (-1, n)).transpose(1, 2).flatten(0, 1)

    live = series("live")
    case = series("case")
    code = series("code")
    group = torch.where(live & (case == 1), 1, torch.where(live & (case == 2), 3, 0))
    if not torch.equal(
        (group == 1), live & (case == 1) & (series("raw_odor").amax(-1) > 0.001)
    ) or not torch.equal(live.sum(0), torch.tensor(meta["episode_lengths"])):
        raise ValueError("case, concentration or episode lengths disagree")
    wander = torch.as_tensor(meta["motion_wander"]).long()
    pieces = []
    for i in range(0, len(live), 32):
        block = slice(i, i + 32)
        end = ~live[block]
        score, eligible = recent_odor(code[block], group[block], end)
        weak, strong = tails(score, eligible, wander)
        conflict, regain = turn_events(code[block], group[block], end)
        pieces.append((score, eligible, weak, strong, conflict, regain))
    score, eligible, weak, strong, conflict, regain = (
        torch.cat(v) for v in zip(*pieces, strict=True)
    )
    kinematics = series("kinematics")
    panels = {}
    for k, which in (("curved", wander == 0), ("wander", wander == 1), ("both", wander >= 0)):
        panels[k] = geometry(score, eligible & which, weak, strong, kinematics)
    return dict(
        source=meta["sha256"],
        demo=meta["demo"],
        n=n,
        conflicts=int(conflict.sum()),
        regain=int(regain.sum()),
        strong=int(strong.sum()),
        weak=int(weak.sum()),
        eligible=int(eligible.sum()),
        panels=panels,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    stats = {
        k: inspect(args.data / ("c4" + q), k) for k, q in [("wind", "wind"), ("v1compat", "puff")]
    }
    print(json.dumps(stats, allow_nan=False), flush=True)
    print(write_new(args.out, stats))
