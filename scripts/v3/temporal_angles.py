"""Angular effort on a fixed recorded path. No actions are generated or issued."""

import argparse
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import read, write_new
from scripts.v3.odor_timing import START, STOP
from scripts.v3.step2_report import require, sealed_read, verify_receipt
from scripts.v3.temporal_data import load_a3
from scripts.v3.temporal_events import ARCHIVES, is_case
from scripts.v3.temporal_rollout import OFFSETS, WORLDS
from scripts.v3.temporal_transfer import load_packet, outcomes

HALF = math.pi / 4
DT = 0.05


def first_feasible(line, budget):
    """Earliest five-point *confirmation*, allowing any sign and smaller amplitudes.

    Before the five-step window the unwrapped body angle is in [-sum, sum].
    Intersect each reachable interval with all 2π translates of the moving
    target cone, preserving disconnected alternatives at the wrap boundary.
    """
    require(
        len(line) == len(budget) + 1
        and np.all(budget >= 0)
        and np.isfinite(line).all()
        and np.isfinite(budget).all(),
        "bad envelope",
    )
    cap = np.r_[0.0, np.cumsum(budget)]
    for start in range(len(line) - 4):
        ranges = [(-cap[start], cap[start])]
        for k in range(start, start + 5):
            after = []
            for lo, hi in ranges:
                shift_min = math.ceil((lo - line[k] - HALF) / math.tau)
                shift_max = math.floor((hi - line[k] + HALF) / math.tau)
                for m in range(shift_min, shift_max + 1):
                    ref = line[k] + math.tau * m
                    left = max(lo, ref - HALF)
                    right = min(hi, ref + HALF)
                    if left <= right:
                        if k == start + 4:
                            return k
                        after.append((left - budget[k], right + budget[k]))
            ranges = after
            if not ranges:
                break
    return None


def angles(bearing, yaw_rate, *, horizon=None):
    """Use pre-action bearings and only the rotations between those samples."""
    require(
        len(bearing) >= 21 and len(yaw_rate) == len(bearing) - 1 and abs(bearing[0]) > HALF,
        "no complete prefix",
    )
    heading = DT * np.r_[0.0, np.cumsum(yaw_rate)]
    sign = float(np.sign(bearing[0]))
    unwrapped = np.unwrap(bearing)
    line = unwrapped + heading
    yaw = sign * heading[20]
    drift = sign * (line[20] - line[0])
    change = sign * (unwrapped[20] - unwrapped[0])
    require(abs((drift - yaw) - change) < 1e-10, "angular terms do not close")
    path = sign * unwrapped[:21]
    budget = DT * np.abs(yaw_rate)
    horizon = len(budget) if horizon is None else horizon
    require(19 <= horizon <= len(budget), "incorrect time cap")
    first = first_feasible(line[: horizon + 1], budget[:horizon])
    return dict(
        crosses=bool(np.any((path <= 0) | (path >= np.pi))),
        heading_deg=math.degrees(yaw),
        line_deg=math.degrees(drift),
        change_deg=math.degrees(change),
        absolute_deg=math.degrees(abs(bearing[20]) - abs(bearing[0])),
        effort_deg=math.degrees(budget[:20].sum()),
        turn_away=bool(yaw < 0),
        growing=bool(abs(bearing[20]) > abs(bearing[0])),
        horizon=horizon,
        earliest=first,
        feasible=first is not None,
    )


def score(bearing, applied, row):
    require(is_case(row), "unregistered case")
    start = row["first"]["confirm"]
    r = row["base"]["range_bin"]
    last = min(start + 75, r - 1)
    require(
        start + 20 <= r < row["base"]["steps"] and row["first"]["response"]["n"] == 20,
        "incorrect range window",
    )
    # r itself is available for the change in the first second even when r=start+20.
    b = bearing[start : max(last, start + 20) + 1].astype(float)
    w = applied[start : start + len(b) - 1, 1].astype(float)
    require(np.isfinite(b).all() and np.isfinite(w).all(), "missing movement sample")
    out = angles(b, w, horizon=last - start)
    require(
        abs((np.sign(b[:20]) * w[:20]).mean() - row["first"]["response"]["applied"]) < 1e-6,
        "wrong command or actuator alignment",
    )
    return out


def describe(rows):
    q = list(rows.values())
    require(len(q) > 0, "no events")
    keys = ("heading_deg", "line_deg", "change_deg", "absolute_deg", "effort_deg")
    return dict(
        n=len(q),
        means={k: float(np.mean([r[k] for r in q])) for k in keys},
        counts={k: sum(r[k] for r in q) for k in ("crosses", "turn_away", "growing", "feasible")},
        short=sum(r["horizon"] < 75 for r in q),
        full=sum(r["feasible"] and r["horizon"] == 75 for r in q),
        early=sum(r["feasible"] and r["earliest"] <= 20 for r in q),
    )


@torch.no_grad()
def run(wave, source, events, out):
    torch.set_num_threads(1)
    path, receipt = verify_receipt(wave, "a3-eval")
    require(receipt["sha256"] == ARCHIVES["a3"], "wrong A-3")
    prior = read(events / "a3.json")
    expected = read(events / "summary.json")["panels"]
    refs = dict(a3=receipt["sha256"], events=file_sha256(events / "a3.json"))
    panels = {}
    with zipfile.ZipFile(path) as z:
        for cell, group in prior.items():
            results = panels[cell] = {}
            for motion in OFFSETS["mechanism"]:
                name = cell + "-" + motion + "/"
                entries = list(
                    map(json.loads, sealed_read(z, receipt, name + "episodes.jsonl").splitlines())
                )
                trace = torch.load(
                    io.BytesIO(sealed_read(z, receipt, name + "trace.pt")),
                    map_location="cpu",
                    weights_only=True,
                )
                for i, rec in enumerate(entries):
                    if rec["scenario"] != "occlusion":
                        continue
                    key = motion + "-" + str(rec["episode_seed"])
                    if is_case(group[key]):
                        results[key] = score(
                            trace["bearing"][i, START:STOP].numpy(),
                            trace["applied"][i, START:STOP].numpy(),
                            group[key],
                        )
            require(len(results) == expected[cell]["a3"]["eligible"]["20"], "lost cases")
    p = load_a3(wave)
    require(p.contract.control_dt == DT, "wrong decision period")
    for world in WORLDS:
        results = panels["mechanism-" + world] = {}
        for motion in OFFSETS["mechanism"]:
            d, note, _ = load_packet(source, world, "mechanism", motion, p)
            refs[world + "-" + motion] = note["digest"]
            rows = outcomes(d)
            for i, s in enumerate(d["seed"]):
                r = rows[str(s)]
                if is_case(r):
                    results[motion + "-" + str(s)] = score(
                        d["kinematics"][START:STOP, i, 1], d["applied"][START:STOP, i], r
                    )
    summaries = {key: describe(rows) for key, rows in panels.items()}
    write_new(out, dict(summary=summaries, records=panels, source=refs))
    print("verified angular envelopes", len(panels), sum(map(len, panels.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("wave", "source", "events", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    run(args.wave, args.source, args.events, args.out)
