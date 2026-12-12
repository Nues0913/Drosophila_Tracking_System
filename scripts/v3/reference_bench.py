"""Time V1's formal PPO batch and a short V2 Stage 2 run on the V3 device.

The reference timing includes rollout and updates. V2 is a secondary diagnostic,
not a substitute for the full training run underlying the V2 paper. Its first
update can be run separately to exercise restoration from an external store.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from flytrack_v3.train import sha256

from scripts.v2.bench import _time_ppo

ROOT = Path(__file__).resolve().parents[2]


def bench_v1(out):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for updates in (2, 6):
        steps, wall = _time_ppo(updates, "cuda", out)
        row = dict(updates=updates, steps=steps, seconds=wall)
        rows.append(row)
        print("V1", row, flush=True)
        (out / f"timing-{updates}.json").write_text(json.dumps(row, indent=2) + "\n")
    elapsed = rows[1]["seconds"] - rows[0]["seconds"]
    if elapsed <= 0:
        raise RuntimeError("nonpositive V1 timing interval")
    return dict(samples=rows, steps_per_s=(rows[1]["steps"] - rows[0]["steps"]) / elapsed)


def config_v2():
    from flytrack_v2.train.ppo import load_ppo_config

    folder = ROOT / "configs/v2/train"
    overrides = yaml.safe_load((folder / "a3_v15.yaml").read_text())["stage2"]
    opts = [f"{k}={json.dumps(v)}" for k, v in overrides.items()]
    # This existing template provides only the 128-row microbatch. Never
    # report a T4 as a 4060. Keep the 1024-row rollout and four PPO epochs.
    cfg = load_ppo_config(
        folder / "ppo.yaml",
        "4060",
        opts
        + [
            "total_env_steps=131072",
            "checkpoint_every=4",
            "warmup.critic_only_updates=1",
            "warmup.actor_ramp_updates=1",
        ],
    )
    if cfg["micro_batch"] != 128 or cfg["rows"] != 1024 or cfg["updates"] != 4:
        raise ValueError("unexpected batch")
    cfg["host"] = "colab-t4"
    return cfg


def bench_v2(init, out, *, pause=False, resume_from=None):
    from flytrack_v2.train.ppo import PPORun

    torch.manual_seed(1)
    cfg = config_v2()
    run = PPORun(cfg, init, 1, torch.device("cuda", 0), out)
    if pause and resume_from:
        raise ValueError("cannot both pause and resume")
    if resume_from:
        if sha256(out / "checkpoint.pt") != resume_from:
            raise ValueError("unverified benchmark checkpoint")
        if json.loads((out / "config.json").read_text()) != run.resolved:
            raise ValueError("benchmark settings changed")
        (out / "STOP").unlink(missing_ok=True)
    else:
        out.mkdir(parents=True, exist_ok=False)
    run.prepare(bool(resume_from))
    if (run.update, run.env_steps) != ((1, 32768) if resume_from else (0, 0)):
        raise ValueError("wrong initial step")
    if pause:
        (out / "STOP").touch(exist_ok=False)
    initial = run.env_steps
    torch.cuda.synchronize()
    start = time.monotonic()
    run.run()
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    expected = 1 if pause else 4
    if (run.update, run.env_steps) != (expected, expected * 32768):
        raise RuntimeError("PPO run incomplete")
    return dict(
        updates=run.update,
        initial=initial,
        steps=run.env_steps,
        seconds=elapsed,
        steps_per_s=(run.env_steps - initial) / elapsed,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        config=run.config_sha256,
        checkpoint=sha256(out / "checkpoint.pt"),
        init=run.init_sha256,
        seed=1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["v1", "v2"], required=True)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--pause", action="store_true")
    parser.add_argument(
        "--resume-from", help="expected SHA-256 of checkpoint read back from storage"
    )
    args = parser.parse_args()
    if args.mode == "v1" and (args.pause or args.init or args.resume_from):
        parser.error("v1 uses the original two-run timing")
    if args.mode == "v2" and not args.init:
        parser.error("provide the seed 1 VO2 Stage 1 artifact")
    torch.set_num_threads(1)
    device = torch.cuda.get_device_name()
    out = args.out.resolve()
    result = (
        bench_v1(out)
        if args.mode == "v1"
        else bench_v2(args.init, out, pause=args.pause, resume_from=args.resume_from)
    )
    result.update(
        device=device, torch=str(torch.__version__), mode=args.mode, script=sha256(__file__)
    )
    name = "interrupted.json" if args.pause else "benchmark.json"
    (out / name).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("BENCH", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
