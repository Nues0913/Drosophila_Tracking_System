"""Resample paired seeds jointly across the two motions within each offset."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from hashlib import file_digest
from itertools import product
from pathlib import Path

import numpy as np

B = 20000
BASE = 2212182049
FIELDS = (
    "success",
    "collision",
    "too_far",
    "target",
    "wall",
    "both",
    "other_miss",
    "tracked",
    "window",
)
GROUPS = ("wind", "v1compat")
MOTIONS = ("curved", "wander")
CASES = ("normal", "occlusion", "noise", "conflict")


def sha(f):
    with f.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read(f):
    return json.loads(f.read_text())


def event(row):
    found = row["outcome"]
    if found not in {"success", "target", "wall", "both", "too_far", "other_miss"}:
        raise ValueError("unknown termination")
    if (found in {"target", "wall", "both"}) != row["collision"]:
        raise ValueError("inconsistent outcome")
    return [
        found == "success",
        row["collision"],
        found == "too_far",
        found == "target",
        found == "wall",
        found == "both",
        found == "other_miss",
        row["tracking_1200"],
        row["tracking_600"],
    ]


def extract(data, off, world, scenario="occlusion", motion=None):
    rows = data["episodes"][str(off)]
    trial = {
        (r["seed"], r["motion"]): r
        for r in rows
        if r["world"] == world
        and r["scenario"] == scenario
        and (motion is None or r["motion"] == motion)
    }
    want = list(
        product(
            range(1_220_100_000 + off, 1_220_100_064 + off), MOTIONS if motion is None else [motion]
        )
    )
    if set(trial) != set(want) or len(
        [
            1
            for r in rows
            if r["world"] == world
            and r["scenario"] == scenario
            and (motion is None or r["motion"] == motion)
        ]
    ) != len(want):
        raise ValueError("unpaired scenarios")
    return [trial[q] for q in want]


def bootstrap(v, seed):
    # The input carries contrasts in outcome, not separately resampled model totals.
    if (
        v.ndim != 4
        or v.shape[1:] != (64, 2, len(FIELDS))
        or len(v) == 0
        or not np.isfinite(v).all()
    ):
        raise ValueError("wrong pairing")
    rng = np.random.default_rng(seed)
    by_scene = v.mean(2)
    out = np.zeros((B, v.shape[-1]))
    for blk in by_scene:
        for i in range(0, B, 1000):
            take = rng.integers(0, 64, (min(B - i, 1000), 64))
            out[i : i + len(take)] += blk[take].mean(1)
    delta = 100 * by_scene.mean((0, 1))
    lo, hi = np.percentile(100 * out / len(by_scene), [2.5, 97.5], axis=0)
    return {
        k: dict(pp=float(y), lo=float(lower), hi=float(h))
        for k, y, lower, h in zip(FIELDS, delta, lo, hi, strict=True)
    }


def compare(old, new, offsets, w, seed):
    v = []
    rescue = Counter()
    for off in offsets:
        a = extract(old, off, w)
        b = extract(new, off, w)

        def value(r):
            return np.array([event(e) for e in r], dtype=float).reshape(64, 2, -1)

        v.append(value(b) - value(a))
        rescue.update(x["outcome"] + "->" + y["outcome"] for x, y in zip(a, b, strict=True))
    delta = np.stack(v)
    n = 128 * len(offsets)
    return dict(
        n=n,
        unique_seeds=n // 2,
        offsets=offsets,
        delta=bootstrap(delta, seed),
        rescued=int((delta[..., 0] == 1).sum()),
        lost=int((delta[..., 0] == -1).sum()),
        flow=dict(sorted(rescue.items())),
    )


def summarize(rows, base, full):
    c = Counter(r["outcome"] for r in rows)
    row = dict(
        n=len(rows),
        success=c["success"],
        collision=c["target"] + c["wall"] + c["both"],
        target=c["target"],
        wall=c["wall"],
        both=c["both"],
        too_far=c["too_far"],
        other_miss=c["other_miss"],
        tracked=sum(round(r["tracking_1200"] * 1200) for r in rows) / (1200 * len(rows)),
        gained=sum(
            r["outcome"] == "success" and a["outcome"] != "success"
            for a, r in zip(base, rows, strict=True)
        ),
        lost=sum(
            r["outcome"] != "success" and a["outcome"] == "success"
            for a, r in zip(base, rows, strict=True)
        ),
    )
    if row["success"] + row["collision"] + row["too_far"] + row["other_miss"] != len(rows):
        raise ValueError("loss breakdown")
    if full:
        stat = Counter(r["event"]["status"] for r in rows)
        if set(stat) - {"no_exit", "recovered", "unrecovered", "censored"}:
            raise ValueError("unexpected recovery outcome")
        row.update(
            window=sum(round(r["tracking_600"] * 600) for r in rows) / (600 * len(rows)),
            recovered=stat["recovered"],
            no_exit=stat["no_exit"],
            censored=stat["censored"],
            exits=len(rows) - stat["no_exit"],
            unrecovered=stat["unrecovered"],
        )
        for group in ("near", "chase"):
            active = [r[group] for r in rows if r[group]["steps"]]
            n = sum(v["steps"] for v in active)
            row[group + "_steps"] = n
            row[group + "_mm"] = (1000 * sum(v["command"] for v in active) / n) if n else None
    return row


def build(root, names, new, output):
    output.mkdir(parents=True, exist_ok=False)
    charts = {}
    counts = []
    episodes = []
    arms = {k: read(root / k / "model.json") for k in names}
    offsets = sorted(map(int, arms[names[0]]["episodes"]))
    sources = {k: sha(root / k / "model.json") for k in names}
    for name in names:
        if sorted(map(int, arms[name]["episodes"])) != offsets or arms[name]["arm"] != name:
            raise ValueError("changed offsets or model")
    if new not in offsets or 1000 not in offsets:
        raise ValueError("missing offset")
    for w in GROUPS:
        panels = [off for off in offsets if off != 25000 or w == "wind"]
        for off in panels:
            for case in CASES:
                for mot in [None, *MOTIONS]:
                    before = extract(arms[names[1]], off, w, case, mot)
                    for k in names:
                        now = extract(arms[k], off, w, case, mot)
                        v = summarize(now, before, case == "occlusion")
                        counts.append(
                            dict(
                                model=k,
                                offset=off,
                                world=w,
                                scenario=case,
                                motion=mot or "pooled",
                                **v,
                            )
                        )
                        if mot is None:
                            for p, q in zip(before, now, strict=True):
                                hidden = case == "occlusion"
                                episodes.append(
                                    dict(
                                        model=k,
                                        offset=off,
                                        world=w,
                                        scenario=case,
                                        motion=q["motion"],
                                        seed=q["seed"],
                                        outcome=q["outcome"],
                                        reference=p["outcome"],
                                        steps=q["steps"],
                                        tracked=round(q["tracking_1200"] * 1200),
                                        tracked_hidden=round(q["tracking_600"] * 600)
                                        if hidden
                                        else None,
                                        recovery=q["event"]["status"] if hidden else None,
                                        near_steps=q["near"]["steps"] if hidden else None,
                                        chase_steps=q["chase"]["steps"] if hidden else None,
                                    )
                                )
        reports = {}
        for k in names[:2]:
            data = reports[k] = {}
            for tag, sub in (
                ("pooled", panels),
                ("new", [new]),
                ("primary", [1000]),
                ("other", [v for v in panels if v not in (new, 1000)]),
            ):
                if sub:
                    data[tag] = compare(
                        arms[k],
                        arms[names[-1]],
                        sub,
                        w,
                        BASE + (0 if w == "wind" else 10) + len(sub),
                    )
        charts[w] = reports
    if len(episodes) != len(names) * sum(1024 if v != 25000 else 512 for v in offsets):
        raise ValueError("wrong row count")
    with (output / "clusters.json").open("x") as f:
        json.dump(
            dict(
                rows=len(episodes),
                arms=list(names),
                offsets=offsets,
                pairs=charts,
                seeds=BASE,
                draws=B,
                source=sources,
                holdout=new,
                table=counts,
            ),
            f,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    for filename, rows in [("breakdown.csv", counts), ("episodes.csv", episodes)]:
        with (output / filename).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
            )
            writer.writeheader()
            writer.writerows(rows)
        print("SEALED", filename, len(rows), sha(output / filename))
    for world, report in charts.items():
        for name, d in report.items():
            for scope in ("pooled", "new", "primary"):
                s = d[scope]
                print(
                    world,
                    name,
                    scope,
                    s["n"],
                    s["rescued"],
                    s["lost"],
                    [
                        (f, round(s["delta"][f]["pp"], 2))
                        for f in ["success", "collision", "too_far"]
                    ],
                )
    return charts


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--arms", nargs=3, default=["vo2", "conflict", "direct"])
    a.add_argument("--holdout", type=int, default=92400)
    args = a.parse_args()
    build(args.root, args.arms, args.holdout, args.output)
