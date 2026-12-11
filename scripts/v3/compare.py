"""Describe paired V3 development results. This entry point cannot pass formal gates."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from flytrack_v3.train import read_rollout


def paired_index(folders):
    records = {}
    setup = None
    for folder in folders:
        run = read_rollout(folder)
        m = run["meta"]
        if m["split"] != "development":
            raise ValueError("only development rollouts are accepted")
        settings = tuple(
            m[key] for key in ("backbone", "protocol", "head", "device", "torch", "scipy")
        )
        if setup is not None and settings != setup:
            raise ValueError("mixed models or environments")
        setup = settings
        t = run["trace"]
        for i, r in enumerate(run["rows"]):
            key = tuple(
                r[k]
                for k in (
                    "train_seed",
                    "episode_seed",
                    "world",
                    "motion",
                    "scenario",
                    "noise_scale",
                )
            )
            if key in records:
                raise ValueError("duplicate development record")
            if (r["contact"] != "none") != r["collision"] or (r["success"] and r["collision"]):
                raise ValueError("inconsistent outcome")
            if r["artifact_sha256"] != (m["head"] or m["backbone"]):
                raise ValueError("mismatched identity")
            n = r["steps"]
            if r["collision"]:
                span = slice(max(0, n - 20), n)
                r["pre_contact"] = {
                    "command_m_s": float(t["command"][i, span, 0].mean()),
                    "applied_m_s": float(t["applied"][i, span, 0].mean()),
                    "closing_m_s": float(t["closing"][i, span].mean()),
                    "target_radial_m_s": float(t["outward"][i, span].mean()),
                    "distance_m": float(t["d"][i, span].mean()),
                }
            records[key] = r
    return setup, records


def describe(rows):
    collisions = [r for r in rows if r["collision"]]
    censored = [r for r in rows if r["reacquisition_censored"] is not None]
    result = {
        "n": len(rows),
        "success": sum(r["success"] for r in rows),
        "collision": len(collisions),
        "miss": sum(not r["success"] and not r["collision"] for r in rows),
        "contacts": dict(Counter(r["contact"] for r in collisions)),
        "phase": dict(Counter(r["contact_phase"] for r in collisions)),
        "mean_speed": mean(r["mean_speed_m_s"] for r in rows),
        "mean_tracking": mean(r["tracking_fraction"] for r in rows),
    }
    if collisions:
        result["last_second"] = {
            k: mean(r["pre_contact"][k] for r in collisions) for k in collisions[0]["pre_contact"]
        }
    if rows[0]["scenario"] == "occlusion":
        result["fixed_window"] = mean(r["fixed_window_tracking"] for r in rows)
        result["survived"] = sum(r["survived_occlusion"] for r in rows)
        result["reacquisition_eligible"] = len(censored)
        if censored:
            result["censored"] = sum(r["reacquisition_censored"] for r in censored)
            result["rmst_s"] = mean(
                22 if r["reacquisition_censored"] else r["reacquisition_time_s"] for r in censored
            )
    return result


def compare(baseline, candidate):
    a, ref = paired_index(baseline)
    b, student = paired_index(candidate)
    if (
        not ref
        or ref.keys() != student.keys()
        or a[:2] + a[3:] != b[:2] + b[3:]
        or a[2]
        or not b[2]
    ):
        raise ValueError("unpaired development runs")
    groups = {}
    for w, motion, scenario in sorted({(k[2], m, k[4]) for k in ref for m in [k[3], "pooled"]}):
        keys = [
            k
            for k in ref
            if k[2] == w and (k[3] == motion or motion == "pooled") and k[4] == scenario
        ]
        pair = [describe([data[k] for k in keys]) for data in (ref, student)]
        groups[f"{w}/{motion}/{scenario}"] = {
            "baseline": pair[0],
            "candidate": pair[1],
            "success_gain": (pair[1]["success"] - pair[0]["success"]) / len(keys),
            "collision_reduction": (pair[0]["collision"] - pair[1]["collision"]) / len(keys),
            "new_successes": sum(student[k]["success"] and not ref[k]["success"] for k in keys),
            "lost_successes": sum(ref[k]["success"] and not student[k]["success"] for k in keys),
        }
    return {"scope": "development_only", "backbone": a[0], "head": b[2], "groups": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2, allow_nan=False))
