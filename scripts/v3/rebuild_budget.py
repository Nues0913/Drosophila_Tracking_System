"""Project a full graph change using archived jobs. Does not train or load a policy."""

import argparse
import json
import tarfile
import zipfile
from pathlib import Path
from statistics import mean

from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import ROOT, read, write_new

VARIANTS = ("VO2", "V2", "O2", "RW2", "ER2")
PHASES = ("stage1", "stage2", "heldout_stage1", "heldout_stage2")
GIB = 1024**3
ROWS = 1024
B_NODES = 8894
EDGE_RATIO = 190347 / 185261


def elapsed(rows):
    """Sum all recorded segments, including work lost on resume."""
    return rows[-1]["wall_s"] + sum(
        a["wall_s"] for a, b in zip(rows, rows[1:], strict=False) if b["wall_s"] < a["wall_s"]
    )


def inventory(paths, records):
    registry = read(ROOT / "configs/v3/backbones.json")
    totals = []
    hashes = {}
    for path in sorted(paths.glob("v2_formal_*_evidence.tar.gz")):
        prefix = path.name.removesuffix("_evidence.tar.gz")
        expected = next(
            line.split()[0]
            for line in (records / (prefix + "_SHA256SUMS")).read_text().splitlines()
            if line.endswith(path.name)
        )
        if file_sha256(path) != expected:
            raise ValueError("wrong training evidence")
        hashes[path.name] = expected
        with tarfile.open(path, "r:gz") as archive:
            commands = [
                json.loads(line)
                for line in archive.extractfile(
                    next(k for k in archive.getnames() if k.startswith("run_"))
                )
            ]
            for key in sorted({r["run"] for r in commands}):
                v, seed = key.split("/")[-2:]
                if v not in VARIANTS:
                    continue
                i = int(seed.removeprefix("seed_"))
                prefix_run = v + "/" + seed
                root = records / "raw" / prefix_run
                if file_sha256(root / "stage2/final/SHA256SUMS") != registry[v][str(i)]:
                    raise ValueError("wrong parent")
                local = read(root / "stage2/final/model_card.json")
                card = json.load(archive.extractfile(prefix_run + "/stage2/final/model_card.json"))
                if card != local:
                    raise ValueError("model card mismatch")
                one, two = card["provenance"]["stages"]
                if (
                    card["state"] != {"central_state_size": 8792, "code_size": 298}
                    or one["sequence"] != {"length": 64, "burn_in": 16}
                    or one["batch_sequences"] != 256
                    or one["pair_weight"] != 10
                    or one["envs_per_instance"] * 4 != ROWS
                    or one["held_out"]["fraction"] != 0.05
                    or not one["readout_normalization"]
                    or [(p["ticks"], p["first_snapshot"]) for p in one["round_plan"]]
                    != [(733, s) for s in (0, 3, 6, 9)]
                    or one["state_stride"] != 16
                    or two["checkpoint_every"] != 25
                    or two["updates"] != 306
                    or two["rows"] != ROWS
                    or two["rollout_steps"] != 32
                    or sum(r["updates"] for r in one["round_plan"]) != 736
                ):
                    raise ValueError("different historic budget")
                entries = [r for r in commands if r["run"] == key]
                if sorted(r["step"] for r in entries) != sorted(PHASES):
                    raise ValueError("incomplete timing log")
                times = {r["step"]: float(r["wall_s"]) for r in entries}
                codes = {r["step"]: r["exit"] for r in entries}
                if any(x != 0 for k, x in codes.items() if k != "stage1") or codes[
                    "stage1"
                ] not in (0, 3):
                    raise ValueError("unexpected exit")
                peak = {}
                for phase in PHASES[:2]:
                    rows = [
                        json.loads(line)
                        for line in archive.extractfile(prefix_run + "/" + phase + "/metrics.jsonl")
                    ]
                    if rows[-1]["env_steps"] != (3002368 if phase == "stage1" else 10027008):
                        raise ValueError("interrupted or wrong end step")
                    peak[phase] = max(x.get("max_memory_allocated", 0) for x in rows) / GIB
                    if phase == "stage2" and len(rows) != 306:
                        times["stage2"] = max(times["stage2"], elapsed(rows))
                hold = []
                for phase in PHASES[2:]:
                    hold.append(
                        sum(
                            1
                            for _ in archive.extractfile(
                                prefix_run + "/" + phase + "/episodes.jsonl"
                            )
                        )
                    )
                if hold != [1600, 1600]:
                    raise ValueError("held-out trial count mismatch")
                bundles = sum(p.stat().st_size for p in root.glob("stage*/final/*") if p.is_file())
                totals.append(
                    dict(
                        variant=v,
                        seed=i,
                        host=one["host"],
                        sizes=bundles,
                        seconds=times,
                        exit_codes=codes,
                        stage2_command_s=next(
                            r["wall_s"] for r in entries if r["step"] == "stage2"
                        ),
                        peak_cuda_gib=peak,
                    )
                )
    if sorted((r["variant"], r["seed"]) for r in totals) != sorted(
        (v, i) for v in VARIANTS for i in range(1, 6)
    ):
        raise ValueError("expected five parents at five seeds each")
    return hashes, totals


def replay_bytes(nodes):
    # fp16 code and counterfactual chemistry; float32 action and its counterfactual.
    per_step = 298 * 2 + 6 * 2 + 2 * 4 * 2 + 4
    snapshots = sum(len(range(s, 733, 16)) for s in (0, 3, 6, 9))
    return dict(
        steps=4 * 733 * ROWS * per_step,
        states=snapshots * ROWS * nodes * 2,
        tags_holdout=4 * ROWS * 4,
        readout=184 * (ROWS - 51) * 10 * 4,
    )


def timing(totals, t4_ppo_s):
    """Calibrate old hardware using each seed's own VO2 PPO wall time."""
    for i in range(1, 6):
        if len({r["host"] for r in totals if r["seed"] == i}) != 1:
            raise ValueError("the same seed must share a timing host")
    parts = {}
    for v in VARIANTS:
        parts[v] = {}
        for k in PHASES:
            hours = 0.0
            for i in range(1, 6):
                group = {r["variant"]: r["seconds"] for r in totals if r["seed"] == i}
                hours += group[v][k] / group["VO2"]["stage2"] * t4_ppo_s * EDGE_RATIO / 3600
            parts[v][k] = hours
    return parts


def grid_seconds(c, archive):
    with zipfile.ZipFile(c / "evidence" / (archive + ".zip")) as z:
        return sum(
            json.loads(z.read(k))["seconds"] for k in z.namelist() if k.endswith("/manifest.json")
        )


def estimate(archive_dir, records, bench, clean, small):
    hashes, totals = inventory(archive_dir, records)
    metadata = read(bench / "benchmark.json")
    if (
        metadata["device"] != "Tesla T4"
        or metadata["mode"] != "v2"
        or metadata["steps"] != 131072
        or metadata["initial"] != 32768
        or metadata["updates"] != 4
        or file_sha256(bench / "checkpoint.pt") != metadata["checkpoint"]
    ):
        raise ValueError("expected T4 V2 timing only")
    metrics = [json.loads(r) for r in (bench / "metrics.jsonl").read_text().splitlines()]
    full = [x["collect_s"] + x["update_s"] for x in metrics if x["actor_on"]]
    if len(full) != 3:
        raise ValueError("benchmark requires three actor updates")
    warm = read(clean / "logs/audit20control/20.json")["seconds"]
    current = read(clean / "logs/control/306.json")["seconds"]
    scenarios = {
        "steady": warm + 286 * mean(full[1:]),
        "mixed": warm + 286 * mean(full),
        "including_short_run_overhead": warm + 286 * metadata["seconds"] / 3,
    }

    def stage1():
        return sum(
            read(clean / f"data/dag{i}/96/model_card.json")["fit_seconds"] for i in range(1, 5)
        )

    collections = [f"c{i}{world}" for i in range(1, 5) for world in ("wind", "puff")]
    collect = sum(grid_seconds(clean, x) for x in collections)
    grid = mean(grid_seconds(clean, x + "-grid") for x in ("base", "student", "control", "capg"))
    repeat = mean(grid_seconds(clean, "repeat-" + x) for x in ("base", "control", "capg"))
    stage1_s = stage1()
    seconds = dict(
        collect=collect,
        stage1_fit=stage1_s,
        ppo=current,
        primary=3 * grid,
        wind_repeat=2 * repeat,
        formal=1600 / 1024 * grid,
    )
    # 900 seconds is the original budget for a restore. Report separately from kernel time.
    adjusted = (sum(seconds.values()) * EDGE_RATIO + 900) / 3600
    estimates = {}
    for tag, anchor in scenarios.items():
        hours = timing(totals, anchor)
        foundation = sum(sum(row.values()) for row in hours.values())
        estimates[tag] = dict(
            anchor_s=anchor,
            times=hours,
            foundation_hours=foundation,
            plus15=foundation + 15 * adjusted,
            plus25=foundation + 25 * adjusted,
        )
    size = read(small / "cpu/B-verified/anatomy.json")
    if size["nodes"] != B_NODES or size["edges"] != 190347:
        raise ValueError("missing B anatomy")
    base_step = (bench / "checkpoint.pt").stat().st_size
    scale_extra = (B_NODES - 8792) * ROWS * 4
    base2 = base_step + 2 * scale_extra
    # The historical V2 PPO collector holds both teacher and student states.
    # The Stage 1 collector only holds one. Use the larger PPO checkpoint as a storage allowance.
    stage2_count = len(set(range(25, 307, 25)) | {306})
    sizes = dict(
        base_replay=sum(replay_bytes(B_NODES).values()),
        base_dagger_checkpoints=4 * base2,
        base_ppo_checkpoints=stage2_count * base2,
        base_finals=mean(r["sizes"] for r in totals) * EDGE_RATIO,
    )
    v3_ppo = sum(
        read(clean / f"receipts/data/control/{k}/checkpoint.pt.json")["bytes"]
        for k in range(48, 289, 48)
    )
    v3_ppo += (clean / "data/control/306/checkpoint.pt").stat().st_size + (
        small / "data/scale/20/checkpoint.pt"
    ).stat().st_size
    v3sizes = dict(
        d3=sum((clean / "evidence" / (k + ".zip")).stat().st_size for k in collections)
        * EDGE_RATIO,
        d3_checkpoints=sum(
            k.stat().st_size for k in (clean / "data").glob("dag*/*/*") if k.is_file()
        )
        * EDGE_RATIO,
        ppo=v3_ppo + 16 * scale_extra,
        traces=(clean / "evidence/control-traces.zip").stat().st_size * 1.5,
    )
    both = sum(sizes.values()) * 25
    return dict(
        sources=hashes,
        jobs=totals,
        wall_s_measured_v2=sum(sum(x["seconds"].values()) for x in totals),
        v2_stage1_warnings=sum(r["exit_codes"]["stage1"] == 3 for r in totals),
        measured_v2_t4=metadata,
        actor_s=full,
        v3_seconds=seconds,
        v3_hours_per_job=adjusted,
        estimates=estimates,
        replay=replay_bytes(B_NODES),
        base_per_job=sizes,
        v3_per_job=v3sizes,
        base_gib=both / GIB,
        plus15_gib=(both + sum(v3sizes.values()) * 15) / GIB,
        plus25_gib=(both + sum(v3sizes.values()) * 25) / GIB,
        environment_steps={
            "bases": 25 * (3002368 + 10027008),
            "extra15": 15 * (640 * 1200 + 10027008),
            "extra25": 25 * (640 * 1200 + 10027008),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ["archive-dir", "records", "bench", "clean", "small", "out"]:
        parser.add_argument("--" + flag, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("out")
    print(write_new(out, estimate(**args)))
