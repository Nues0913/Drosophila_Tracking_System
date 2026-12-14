"""A0. Retrospective kinematics of one sealed development trace. No new rollouts."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_compare import load_grid, range_outcome
from scripts.v3.circuit_io import read, write_new

START, STOP = 160, 760
LABELS = ("success", "target", "wall", "both", "too_far", "other_miss")


def first(mask, steps=5):
    """First sustained event onset. No imputation beyond observed frames."""
    if len(mask) < steps:
        return None
    hits = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask, steps).all(-1))
    return int(hits[0]) if len(hits) else None


def drift(bearing, distance):
    off = np.abs(bearing) > np.pi / 4
    begin = first(off)
    far = first(distance > 2)
    observed = begin is not None and begin + 80 <= len(off)
    return dict(
        deviation=begin,
        far=far,
        deviation_first=None if far is None else begin is not None and begin < far,
        recovered4=bool(first(~off[begin : begin + 80]) is not None) if observed else None,
        gap_s=None if begin is None or far is None else (far - begin) * 0.05,
    )


def approach(x, i, j, end):
    """Align one second ending with the collision decision to a live visible pair."""
    if end - 20 < START or end > STOP or not x["live"][j, end - 1]:
        return None
    ii = np.array([i, j])
    interval = slice(end - 20, end)
    speed = x["applied"][ii, end - 21 : end - 1, 0].astype(float)
    applied = x["applied"][ii, interval, 0].astype(float)
    wanted = x["command"][ii, interval, 0].astype(float)
    direction = np.cos(x["bearing"][ii, interval].astype(float))
    outward = x["outward"][ii, interval].astype(float)
    closing = x["closing"][ii, interval].astype(float)
    np.testing.assert_allclose(speed * direction - outward, closing, atol=1e-6, rtol=0)
    dv = (speed[0] - speed[1]) * direction.mean(0)
    db = (direction[0] - direction[1]) * speed.mean(0)
    target = outward[1] - outward[0]
    np.testing.assert_allclose(dv + db + target, closing[0] - closing[1], atol=2e-6, rtol=0)
    return dict(
        applied=float(applied[0].mean()),
        reference=float(applied[1].mean()),
        command=float(wanted[0].mean()),
        ref_command=float(wanted[1].mean()),
        speed_change=float(applied[0, -5:].mean() - applied[0, :5].mean()),
        command_change=float(wanted[0, -5:].mean() - wanted[0, :5].mean()),
        applied_excess=float((applied[0] - applied[1]).mean()),
        brake_limited_steps=int((applied[0] > wanted[0] + 1e-6).sum()),
        closing=float(closing[0].mean()),
        ref_closing=float(closing[1].mean()),
        own_speed=float(dv.mean()),
        bearing=float(db.mean()),
        target_motion=float(target.mean()),
    )


def evaluate(rows, x):
    normal = {r["episode_seed"]: j for j, r in enumerate(rows) if r["scenario"] == "normal"}
    if len(normal) != 64:
        raise ValueError("missing visible references")
    output = []
    for i, r in enumerate(rows):
        if r["scenario"] != "occlusion":
            continue
        j = normal[r["episode_seed"]]
        label = range_outcome(r)[0]
        if label == "contact":
            label = r["contact"]
        shared = min(STOP, r["steps"], rows[j]["steps"])
        window = slice(START, shared)
        out = dict(
            seed=r["episode_seed"],
            motion=r["motion"],
            world=r["world"],
            label=label,
            phase=r["contact_phase"],
            common_steps=max(0, shared - START),
            event=drift(x["bearing"][i, window], x["d"][i, window]),
            normal=drift(x["bearing"][j, window], x["d"][j, window]),
            paired_start_distance_delta=None
            if shared <= START
            else float(abs(x["d"][i, START] - x["d"][j, START])),
            paired_start_bearing_delta=None
            if shared <= START
            else float(abs(x["bearing"][i, START] - x["bearing"][j, START])),
        )
        if label == "target" and r["contact_phase"] == "during":
            out["brake"] = approach(x, i, j, r["steps"])
        output.append(out)
    return output


def summarize(rows):
    def events(group, key):
        data = [r[key] for r in rows if r["label"] == group]
        gaps = [r["gap_s"] for r in data if r["gap_s"] is not None]
        return dict(
            n=len(data),
            deviated=sum(r["deviation"] is not None for r in data),
            far=sum(r["far"] is not None for r in data),
            deviated_first=sum(r["deviation_first"] is True for r in data),
            observed4=sum(r["recovered4"] is not None for r in data),
            recovered4=sum(r["recovered4"] is True for r in data),
            median_gap_s=float(np.median(gaps)) if gaps else None,
        )

    brake = [r["brake"] for r in rows if r.get("brake")]
    offsets = [r for r in rows if r["common_steps"] > 0]
    return dict(
        counts={k: sum(r["label"] == k for r in rows) for k in LABELS},
        target_phase=dict(Counter(r["phase"] for r in rows if r["label"] == "target")),
        max_start_distance_delta=max(
            (r["paired_start_distance_delta"] for r in offsets), default=None
        ),
        max_start_bearing_delta=max(
            (r["paired_start_bearing_delta"] for r in offsets), default=None
        ),
        drift={
            g: {k: events(g, k) for k in ("event", "normal")}
            for g in ("success", "too_far", "target")
        },
        target_last_second=dict(
            pairs=len(brake),
            faster=sum(k["applied_excess"] > 0 for k in brake),
            slowing=sum(k["speed_change"] < 0 for k in brake),
            limited_steps=sum(k["brake_limited_steps"] for k in brake),
            means={k: float(np.mean([r[k] for r in brake])) for k in brake[0]} if brake else {},
        ),
    )


def audit(root):
    grid = root / "evidence/control-grid.zip"
    traces = root / "evidence/control-traces.zip"
    meta = root / "data/control/306/model_card.json"
    sources = {}
    for p in (grid, traces, meta):
        rel = p.relative_to(root).as_posix()
        r = read(root / "receipts" / (rel + ".json"))
        h = file_sha256(p)
        if not h == r["sha256"] == r["drive_readback"] == r["colab"]:
            raise ValueError(rel)
        sources[rel] = h
    card = read(meta)
    grid_rows, identity, refs = load_grid([grid])
    if (
        card["checkpoint"] != "d0d227bf64cd9e1298ca39ba3ec9c1db23404d4a967a3eef6f2d9c40e912002f"
        or identity["vectors"] != card["vectors"]
        or identity["dynamics"] != card["dynamics"]
        or identity["offset"] != 1000
        or identity["seed"] != 1
        or identity["n"] != 64
    ):
        raise ValueError("expected the original clean control")
    records = []
    with zipfile.ZipFile(grid) as g, zipfile.ZipFile(traces) as t:
        for ref in refs:
            key = ref["manifest"]
            m = json.loads(g.read(key))
            blob = t.read(key.replace("manifest.json", "trace.pt"))
            if hashlib.sha256(blob).hexdigest() != m["trace"]:
                raise ValueError("wrong trace")
            rows = grid_rows[m["world"], m["motion"]]
            x = {
                k: v.numpy()
                for k, v in torch.load(
                    io.BytesIO(blob), map_location="cpu", weights_only=True
                ).items()
            }
            np.testing.assert_array_equal(x["live"].sum(1), [r["steps"] for r in rows])
            records += evaluate(rows, x)
    if len(records) != 256:
        raise ValueError("missing development cells")
    return dict(
        sources=sources,
        identity=identity,
        records=records,
        summary={
            f"{w}/{m}": summarize(
                [r for r in records if r["world"] == w and (m == "all" or r["motion"] == m)]
            )
            for w in ["wind", "v1compat"]
            for m in ["all", "curved", "wander"]
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(write_new(args.out, audit(args.source)))
