"""Recompute descriptive, paired GRU2 and VO2 contrasts from published V2 tables only."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from flytrack_v2.eval.runner import pooled_slope

from scripts.v3.circuit_io import write_new
from scripts.v3.reproduce_v2 import audit, index, prepare, read

MODELS = ("GRU2", "VO2")


def category(row):
    return "hit" if row["collision"] else "success" if row["success"] else "miss"


def summary(table):
    rows = list(table.values())
    slopes = [pooled_slope([r for r in rows if r["train_seed"] == s]) for s in range(1, 6)]
    return dict(
        n=len(rows),
        success=sum(r["success"] for r in rows),
        collision=sum(r["collision"] for r in rows),
        aligned_slope=mean(slopes),
        aligned_by_seed=slopes,
        command_m_s=mean(r["mean_speed_m_s"] for r in rows),
        applied_sd_m_s=mean(r["speed_std_m_s"] for r in rows),
        bearing_deg=mean(r["bearing_error_deg"] for r in rows),
    )


def historical(directory):
    raw = prepare(directory, False)
    audit(raw)
    main = {}
    locked = {}
    normal = {}
    for i in range(1, 6):
        seed = raw / f"seed_{i}"
        episodes = index(
            r
            for r in read(seed / "episodes.jsonl")
            if r["variant"] in MODELS and r["run_id"].endswith(":main")
        )
        for run in ("main", "speed_clamp"):
            measures = index(
                r
                for r in read(seed / "secondary.jsonl")
                if r["variant"] in MODELS and r["run"] == run
            )
            for k, row in measures.items():
                if k not in episodes:
                    raise ValueError("inconsistent secondary identifiers")
                if run == "speed_clamp":
                    if k[3] != "normal" or abs(row["mean_speed_m_s"] - 0.2) > 1e-6:
                        raise ValueError("not a 0.20 m/s normal episode")
                    locked[k] = row
                elif k[2:4] == ("wind", "occlusion") or k[3] == "normal":
                    # Secondary speed is the command. Episode SD is the realized speed.
                    both = {**episodes[k], **row}
                    (normal if k[3] == "normal" else main)[k] = both
    if normal.keys() != locked.keys() or len(normal) != 4000 or len(main) != 2000:
        raise ValueError("invalid clamp or occlusion pairing")
    groups = {v: {k[1:]: r for k, r in main.items() if k[0] == v} for v in MODELS}
    g, f = groups.values()
    if g.keys() != f.keys():
        raise ValueError("environment seeds differ")
    transitions = Counter(category(f[k]) + "_to_" + category(g[k]) for k in f)
    output = {}
    for model, rows in groups.items():
        visible = {k: r for k, r in normal.items() if k[0] == model}
        normal_stats = summary(visible)
        normal_stats.update(
            fixed_collision=sum(locked[k]["collision"] for k in visible),
            fixed_success=sum(locked[k]["success"] for k in visible),
        )
        output[model] = dict(
            normal_both_worlds=normal_stats,
            wind_occlusion=summary(rows),
            both_full_length=summary(
                {k: r for k, r in rows.items() if f[k]["steps"] == g[k]["steps"] == 1200}
            ),
            both_success=summary(
                {k: r for k, r in rows.items() if f[k]["success"] and g[k]["success"]}
            ),
        )
    return dict(source="published V2 only", models=output, vo2_to_gru2=transitions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print("HISTORICAL", write_new(args.out, historical(args.root)))
