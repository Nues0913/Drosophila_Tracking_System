"""Exclusive throughput check. The replay never supplies weights to a formal actor."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from flytrack_core.contracts import file_sha256
from flytrack_v3.deterministic import disable_tf32

from scripts.v2.bench import ppo_config
from scripts.v3 import circuit_ppo, reference_bench
from scripts.v3.circuit_io import ROOT, read, write_new
from scripts.v3.fixed_train import Trial, audit_ppo

REVISION = "60b973c034797060cf690e77cef4aadc0b071c4c"
DEVICE = "NVIDIA GeForce RTX 3090"
SEED = 4
BATCH = 32768


def interval(short, long):
    """Difference of two complete, freshly started V1 runs, using the original batch."""
    for row, updates in zip((short, long), (2, 6), strict=True):
        if (
            row["updates"] != updates
            or row["steps"] != 2048 * updates
            or not math.isfinite(row["seconds"])
            or row["seconds"] <= 0
        ):
            raise ValueError("invalid V1 timing")
    delta = long["seconds"] - short["seconds"]
    if delta <= 0:
        raise ValueError("nonpositive V1 interval")
    return dict(steps=8192, seconds=delta, steps_per_s=8192 / delta)


def bench_v1(out):
    rows = []
    for updates in (2, 6):
        root = out / f"ppo_{updates}"
        cfg = ppo_config(updates, root)
        config = out / f"config-{updates}.yaml"
        config.write_text(yaml.safe_dump(cfg))
        # Run the unmodified V1 CLI in an independent process. Enforce the same TF32
        # policy before V1 imports its trainer and capture the process-specific peak.
        program = """
import json,runpy,sys,torch
from pathlib import Path
from flytrack_v3.deterministic import disable_tf32
disable_tf32()
output=Path(sys.argv.pop(1))
try:
    runpy.run_module("flytrack_train", run_name="__main__")
finally:
    torch.cuda.synchronize()
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise ValueError("TF32 policy changed")
    output.write_text(json.dumps(dict(peak_mib=torch.cuda.max_memory_allocated()/2**20)))
"""
        peak = out / f"peak-{updates}.json"
        args = [
            sys.executable,
            "-c",
            program,
            str(peak),
            "ppo",
            "--config",
            str(config),
            "--device",
            "cuda",
        ]
        start = time.monotonic()
        subprocess.run(args, check=True, cwd=ROOT)
        seconds = time.monotonic() - start
        progress = read(root / "progress.json")
        if (
            progress["phase"] != "complete"
            or progress["seed"] != 0
            or progress["environment_steps"] != cfg["train"]["total_steps"]
        ):
            raise ValueError("incomplete V1 timing")
        row = dict(
            updates=updates,
            steps=progress["environment_steps"],
            seconds=seconds,
            peak_mib=read(peak)["peak_mib"],
            checkpoint=file_sha256(root / "training_checkpoint.pt"),
        )
        rows.append(row)
        write_new(out / f"timing-{updates}.json", row)
    return dict(samples=rows, peak_mib=max(r["peak_mib"] for r in rows), **interval(*rows))


def bench_v2(out, init):
    from flytrack_v2.train.ppo import PPORun

    cfg = reference_bench.config_v2()
    cfg["host"] = "gputw-rtx3090"
    torch.manual_seed(1)
    root = out / "stage2"
    run = PPORun(cfg, init, 1, torch.device("cuda", 0), root)
    root.mkdir()
    run.prepare(False)
    if (run.update, run.env_steps) != (0, 0):
        raise ValueError("unexpected V2 starting point")
    torch.cuda.synchronize()
    start = time.monotonic()
    run.run()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    if (run.update, run.env_steps) != (4, 4 * BATCH):
        raise ValueError("incomplete V2 benchmark")
    return dict(
        steps=run.env_steps,
        seconds=elapsed,
        steps_per_s=run.env_steps / elapsed,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        seed=1,
        checkpoint=file_sha256(run.checkpoint_path()),
        config=run.config_sha256,
        init=run.init_sha256,
    )


def bench_v3(out, models, replay, expected):
    if (replay / "ppo/306").exists() or not read(replay / "gate.json")["gate"]["eligible"]:
        raise ValueError("expected a private copy through update 288")
    source = replay / "ppo/288"
    before = audit_ppo(source, models, "VO2", SEED, 288, REVISION)
    if before["checkpoint"] != expected or before["env_steps"] != 288 * BATCH:
        raise ValueError("unverified replay input")
    trial = Trial(replay, models, REVISION, "VO2", SEED)
    args = trial.ppo_args(288)
    if args.resume != source or args.updates != 306 or args.until is not None:
        raise ValueError("unexpected budget")
    torch.cuda.synchronize()
    started = time.monotonic()
    circuit_ppo.run(args)
    torch.cuda.synchronize()
    wall = time.monotonic() - started
    after = audit_ppo(replay / "ppo/306", models, "VO2", SEED, 306, REVISION)
    if (
        before["identity"] != after["identity"]
        or after["actor_steps"] - before["actor_steps"] != 18 * 32
    ):
        raise ValueError("changed actor or updater")
    steps = after["env_steps"] - before["env_steps"]
    seconds = after["fit_seconds"] - before["fit_seconds"]
    if steps != 18 * BATCH or not 0 < seconds <= wall:
        raise ValueError("not a complete interval")
    return dict(
        steps=steps,
        seconds=seconds,
        steps_per_s=steps / seconds,
        peak_mib=after["peak_allocated_mib"],
        seed=SEED,
        checkpoint=after["checkpoint"],
        dynamics=after["dynamics"],
        source=expected,
        start=288,
        end=306,
        revision=REVISION,
        wall_seconds=wall,
        inclusive_steps_per_s=steps / wall,
    )


def summary(records):
    if set(records) != {"v1", "v2", "v3"}:
        raise ValueError("missing timing")
    serial = None
    for mode, steps in (("v1", 8192), ("v2", 4 * BATCH), ("v3", 18 * BATCH)):
        r = records[mode]
        if (
            r["device"] != DEVICE
            or r["tf32"]
            or r["steps"] != steps
            or r["mode"] != mode
            or r["torch"] != "2.9.1+cu126"
            or not r["exclusive"]
            or r["peak_mib"] <= 0
            or not math.isfinite(r["seconds"])
            or r["seconds"] <= 0
            or not math.isclose(r["steps_per_s"], steps / r["seconds"], rel_tol=1e-12)
        ):
            raise ValueError("inconsistent measurement")
        if serial is None:
            serial = r["device_id"]
        if not serial or r["device_id"] != serial:
            raise ValueError("not the same device")
    if any(records["v1"][k] != v for k, v in interval(*records["v1"]["samples"]).items()):
        raise ValueError("inconsistent V1 timing")
    last = records["v3"]
    if (last["seed"], last["revision"], last["start"], last["end"]) != (SEED, REVISION, 288, 306):
        raise ValueError("incorrect V3 interval")
    if not last["wall_seconds"] >= last["seconds"] or not math.isclose(
        last["inclusive_steps_per_s"], last["steps"] / last["wall_seconds"], rel_tol=1e-12
    ):
        raise ValueError("inclusive V3 timing mismatch")
    ratios = {mode: last["steps_per_s"] / records[mode]["steps_per_s"] for mode in ("v1", "v2")}
    return dict(
        ratios=ratios,
        passed=ratios["v1"] >= 1.0,
        stretch=ratios["v1"] >= 5.0,
        wall_ratio=last["inclusive_steps_per_s"] / records["v1"]["steps_per_s"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("v1", "v2", "v3"))
    p.add_argument("out", type=Path)
    p.add_argument("--init", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--replay", type=Path)
    p.add_argument("--expected")
    args = p.parse_args()
    key = os.environ["CUDA_VISIBLE_DEVICES"]
    if not key.startswith("GPU-") or "," in key:
        raise ValueError("need one device")
    processes = subprocess.check_output(
        ["nvidia-smi", "--id=" + key, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if processes:
        raise ValueError("another compute process is present")
    disable_tf32()
    torch.set_num_threads(1)
    if (
        os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_name() != DEVICE
    ):
        raise ValueError("hardware does not match the pre-registered worker")
    free = torch.cuda.mem_get_info()[0]
    if free < 22 * 2**30:
        raise ValueError("device not idle at entry")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == "v1":
        result = bench_v1(args.out)
    elif args.mode == "v2":
        result = bench_v2(args.out, args.init)
    else:
        result = bench_v3(args.out, args.models, args.replay, args.expected)
    result.update(
        mode=args.mode,
        script=file_sha256(Path(__file__)),
        device=DEVICE,
        torch=str(torch.__version__),
        device_id=hashlib.sha256(key.encode()).hexdigest(),
        tf32=torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32,
        exclusive=not processes,
        free_at_start=free,
    )
    write_new(args.out / "benchmark.json", result)
    print("BENCHMARK", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
