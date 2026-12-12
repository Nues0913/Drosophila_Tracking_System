"""Run one exclusive ROS/Gazebo cell from a sourced ROS workspace.

Pass a distinct output directory each time. No compose daemon or privileged
container access is used by the runner. Each worker gets a new process group.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from flytrack_v3.train import sha256


def stop(workers):
    for sig, wait in ((signal.SIGINT, 8), (signal.SIGTERM, 4), (signal.SIGKILL, 3)):
        for p in workers:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        end = time.monotonic() + wait
        for p in workers:
            try:
                p.wait(timeout=max(0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
        if all(p.poll() is not None for p in workers):
            return


def run(args):
    out, actor = args.out.resolve(), args.artifact.resolve()
    card_path = actor / "model_card.json"
    card = json.loads(card_path.read_text())
    if card["spec_version"] != "v3":
        raise ValueError("Requires a V3 export")
    seed = card["provenance"]["train_seed"]
    contract = actor / "base/sensor_contract.json"
    if not contract.exists() or args.episodes <= 0 or args.seconds <= 0:
        raise ValueError("Missing contract or invalid horizon")
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env.update(
        GZ_PARTITION=f"flytrack-v3-{os.getpid()}",
        GZ_IP="127.0.0.1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
    )
    env.pop("FLYTRACK_V3_CPU_LIBRARY", None)
    if args.compact:
        env["FLYTRACK_V3_CPU_LIBRARY"] = str(args.compact.resolve(strict=True))
    workers = []
    manifest = {
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "card": sha256(card_path),
        "variant": card["variant"],
        "training_seed": seed,
        "compact": sha256(args.compact) if args.compact else None,
        "narrow": sha256(args.narrow) if args.narrow else None,
        "commands": {},
    }

    def start(name, command):
        if args.policy_cpu is not None:
            available = os.sched_getaffinity(0)
            if args.policy_cpu not in available or len(available) < 2:
                raise ValueError("Need an available policy CPU and at least one other CPU")
            cpus = {args.policy_cpu} if name == "policy" else available - {args.policy_cpu}
            command = ["taskset", "-c", ",".join(map(str, sorted(cpus))), *command]
        manifest["commands"][name] = command
        (out / "launch.json").write_text(json.dumps(manifest, indent=2) + "\n")
        with (out / f"{name}.log").open("x") as f:
            workers.append(
                subprocess.Popen(
                    command, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
                )
            )
        print(f"Started {name} (pid {workers[-1].pid})", flush=True)

    common = ["--ros-args", "-p", "use_sim_time:=true", "-p", f"artifact:={actor}"]
    try:
        start(
            "eval",
            [
                sys.executable,
                "-c",
                "from flytrack_eval.evaluator_node import main; main()",
                *common,
                "-p",
                f"training_seed:={seed}",
                "-p",
                f"output_dir:={out}",
            ],
        )
        body = "from flytrack_policy.node import main\n"
        if args.narrow:
            body += "from flytrack_v3.narrow import NarrowInference\n"
            body += f"with NarrowInference({str(args.narrow.resolve())!r}): main()"
        else:
            body += "main()"
        start(
            "policy",
            [
                sys.executable,
                "-c",
                body,
                *common,
                "-p",
                f"sensor_contract_json:={contract}",
                "-p",
                "device:=cpu",
                "-p",
                "vision_kernel:=subrays",
                "-p",
                f"world:={args.world}",
            ],
        )
        start(
            "sim",
            [
                "ros2",
                "launch",
                "flytrack_bringup",
                "world.launch.py",
                f"scenario:={args.scenario}",
                f"target_motion:={args.motion}",
                f"seed:={args.base}",
                f"training_seed:={seed}",
                f"max_episodes:={args.episodes}",
                f"clock_ms:={args.clock_ms}",
                f"episode_seconds:={args.seconds:g}",
                f"world:={args.world}",
                f"sensor_contract:={contract}",
            ],
        )
        path = out / "episodes.jsonl"
        start_time = time.monotonic()
        last = 0
        while time.monotonic() - start_time < args.timeout:
            if "process has died" in (out / "sim.log").read_text(errors="replace"):
                raise RuntimeError("Gazebo launch reported a failed worker")
            if any(p.poll() is not None for p in workers):
                raise RuntimeError("A ROS worker exited before completion")
            if path.is_file():
                rows = [
                    json.loads(line)
                    for line in path.read_text().splitlines(keepends=True)
                    if line.endswith("\n")
                ]
                if len(rows) > last:
                    print(f"{len(rows)}/{args.episodes}", rows[-1], flush=True)
                    last = len(rows)
                if last >= args.episodes:
                    if last != args.episodes or any(
                        r["model_card_sha256"] != manifest["card"]
                        or r["seed"] != seed
                        or r["variant"] != card["variant"]
                        or r["scenario"] != args.scenario
                        or r["target_motion"] != args.motion
                        or r["environment_seed"] != args.base + i
                        or not r["valid_episode"]
                        for i, r in enumerate(rows)
                    ):
                        raise ValueError("Incomplete or mismatched cell")
                    return
            time.sleep(0.5)
        raise TimeoutError("Cell timed out")
    finally:
        stop(workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--narrow", type=Path)
    backend.add_argument("--compact", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--world", choices=["v1compat", "wind"], required=True)
    parser.add_argument("--motion", choices=["curved", "wander"], required=True)
    parser.add_argument(
        "--scenario", choices=["normal", "occlusion", "noise", "conflict"], required=True
    )
    parser.add_argument("--base", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--policy-cpu", type=int)
    parser.add_argument("--clock-ms", type=int, choices=(1, 2, 5, 10), default=1)
    parser.add_argument("--timeout", type=float, default=1800)
    run(parser.parse_args())
