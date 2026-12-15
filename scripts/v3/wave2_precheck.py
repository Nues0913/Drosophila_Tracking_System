"""Rebuild the fixed sensory calibration from clean D3, without fitting to evaluation data.

Contact labels are only examined in the retrospective, non-overlapping diagnostic.
They are never used to set weights, quantiles, or training targets.
"""

import argparse
import json
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.train.config import MOTION_NAMES, WORLD_NAMES
from flytrack_v3.ppo_wave2 import LEVELS, WIDTH, braking, empty_tail, turn_events

from scripts.v3.circuit_io import read, write_new


def calibrate(code, valid):
    """Independent float64 reference for all overlapping, consecutive case 1 windows."""
    levels = (code[..., 289].double() + code[..., 291].double()) / 2
    sample = levels.unfold(0, WIDTH, 1).mean(-1)[valid.unfold(0, WIDTH, 1).all(-1)]
    if not len(sample):
        raise ValueError("empty D3 calibration stratum")
    return tuple(round(float(torch.quantile(sample, q)), 6) for q in (0.75, 0.95))


def next_second(score, eligible, live, contacts):
    """D3 diagnostic only. Rank non-overlapping blocks within the given stratum."""
    t = torch.arange(180, 760, WIDTH)
    take = eligible[t - 1] & live[t]
    events = ((contacts == 1) & live).unfold(0, WIDTH, 1).any(-1)[t][take]
    order = score[t - 1][take].argsort(descending=True, stable=True)
    n = len(order) // 4
    return dict(
        windows=len(events), hits=int(events.sum()), top=n, top_hits=int(events[order[:n]].sum())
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
    raw = series("raw_odor")
    present = live & (case == 1)
    if not torch.equal(
        present, present & (raw.amax(-1) > 0.001) & (code[..., 296] > 0.5)
    ) or not torch.equal(live.sum(0), torch.tensor(meta["episode_lengths"])):
        raise ValueError("case, concentration or episode lengths disagree")
    group = torch.where(live & (case == 2), 3, 0)
    group = torch.where(present, torch.where(raw.mean(-1) >= 0.2, 1, 2), group)
    wander = torch.as_tensor(meta["motion_wander"]).long()
    tags = torch.stack([torch.full_like(wander, WORLD_NAMES.index(world)), wander, 0 * wander], 1)
    pieces = []
    tail = empty_tail(n, "cpu")
    for i in range(0, len(live), 32):
        block = slice(i, i + 32)
        end = ~live[block]
        weight, tail, score, eligible = braking(code[block], group[block], end, tags, tail)
        conflict, regain = turn_events(code[block], group[block], end)
        pieces.append((score, eligible, weight, conflict, regain))
    score, eligible, weight, conflict, regain = (torch.cat(v) for v in zip(*pieces, strict=True))
    whole = braking(code, group, ~live, tags, empty_tail(n, "cpu"))
    for x, y in zip((weight, tail, score, eligible), whole, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    panels = {}
    for i, name in enumerate(MOTION_NAMES):
        take = wander == i
        pair = calibrate(code[:, take], present[:, take])
        if pair != LEVELS[2 * WORLD_NAMES.index(world) + i]:
            raise ValueError("D3 calibration has changed")
        panels[name] = dict(
            levels=pair,
            eligible=int(eligible[:, take].sum()),
            selected=int((weight[:, take] > 0).sum()),
            mass=float(weight[:, take].double().sum()),
            following=next_second(
                score[:, take], eligible[:, take], live[:, take], series("hits")[:, take]
            ),
        )
    return dict(
        source=meta["sha256"],
        demo=meta["demo"],
        n=n,
        conflicts=int(conflict.sum()),
        regain=int(regain.sum()),
        whole_equals_split=True,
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
