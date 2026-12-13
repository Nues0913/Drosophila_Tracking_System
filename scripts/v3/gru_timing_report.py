"""Validate all ten independent GRU2 timing cells and aggregate paired endpoints."""

import argparse
import json
import math
from pathlib import Path

from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings
from scripts.v3.gru_report import SEEDS, paired, require, validate_row
from scripts.v3.gru_timing import GROUPS, LAG, OFFSETS, ONSET, RELEASE, N


def summarize(rows, control):
    out = paired(rows, control)
    steps = sum(r["window_live_steps"] for r in rows)
    require(steps > 0, "empty command window")
    speed = sum(r["speed_sum"] for r in rows) / steps
    square = sum(r["speed_sq_sum"] for r in rows) / steps
    return dict(
        **out,
        live_steps=steps,
        command_mean=speed,
        command_sd=math.sqrt(max(0, square - speed**2)),
        turn_abs=sum(r["turn_abs_sum"] for r in rows) / steps,
    )


def validate_command(r):
    n = r["window_live_steps"]
    first, second = r["speed_sum"], r["speed_sq_sum"]
    require(
        0 <= first <= 0.5 * n
        and 0 <= second <= 0.5 * first + 1e-8
        and first**2 <= n * second + 1e-8
        and 0 <= r["turn_abs_sum"] <= 1.5 * n,
        "invalid command moments",
    )
    if r["intervention"].startswith("fixed"):
        v = int(r["intervention"][-2:]) / 100
        require(
            abs(first - v * n) < 1e-4 and abs(second - 2 * v * first + n * v * v) < 1e-8,
            "bad constant speed",
        )


def report(root, revision):
    arms = {k: [] for k in GROUPS}
    inputs = []
    frozen = {}
    cfg, _ = settings()
    for seed in SEEDS:
        parent = read(REGISTRY)["GRU2"][str(seed)]
        for motion, offset in OFFSETS.items():
            path = root / f"timing-{seed}-{motion}"
            manifest = path / "manifest.json"
            m = read(manifest)
            ids = episode_numbers(cfg, "mechanism", seed, offset, N)
            expected = dict(
                study="gru-timing",
                source="GRU2",
                motion=motion,
                train_seed=seed,
                revision=revision,
                protocol=file_sha256(DEV),
                arms=list(GROUPS),
                parent=parent,
                window=[ONSET, RELEASE],
                lag=LAG,
                pre_window_identical=True,
                sham_identical=True,
                episode_seeds=ids,
                smoke=False,
                episodes=file_sha256(path / "episodes.jsonl"),
            )
            for k, v in expected.items():
                require(m[k] == v, f"invalid timing {k}")
            require(frozen.setdefault(seed, m["frozen"]) == m["frozen"], "policy changed")
            require(0 <= m["onset_max_distance_m"] <= 0.01, "incorrect timing onset")
            inputs.append(
                dict(
                    id=path.name,
                    manifest=file_sha256(manifest),
                    seconds=m["seconds"],
                    onset_m=m["onset_max_distance_m"],
                    exposed=m["exposed_per_group"],
                )
            )
            rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
            require(len(rows) == N * len(GROUPS), "incomplete timing grid")
            for i, row in enumerate(rows):
                k = GROUPS[i // N]
                require(
                    (
                        row["run_id"],
                        row["variant"],
                        row["train_seed"],
                        row["scenario"],
                        row["world"],
                        row["motion"],
                        row["episode_seed"],
                        row["intervention"],
                        row["commit"],
                        row["artifact_sha256"],
                    )
                    == (
                        "gru-timing",
                        "GRU2",
                        seed,
                        "occlusion",
                        "wind",
                        motion,
                        ids[i % N],
                        k,
                        revision,
                        parent,
                    ),
                    "wrong timing arm or provenance",
                )
                validate_row(row)
                validate_command(row)
                reference = rows[i % N]
                require(
                    reference["live_at_onset"] == row["live_at_onset"], "different onset survival"
                )
                if k == "sham":
                    require({**row, "intervention": "intact"} == reference, "timing sham failed")
                arms[k].append(row)
    out = {}
    for task in ("both", *OFFSETS):
        selected = {
            k: [r for r in rows if task == "both" or r["motion"] == task]
            for k, rows in arms.items()
        }
        out[task] = {k: summarize(rows, selected["intact"]) for k, rows in selected.items()}
    return dict(study="gru-timing", revision=revision, audit=inputs, behavior=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.root, args.revision)
    print("VERIFIED", len(result["audit"]), write_new(args.out, result))
    for k, r in result["behavior"]["both"].items():
        print(
            k,
            r["success"],
            r["collision"],
            r["too_far"],
            round(r["tracked"], 4),
            round(r["command_mean"], 4),
            round(r["command_sd"], 4),
        )
