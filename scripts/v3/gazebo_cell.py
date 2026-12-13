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
from types import SimpleNamespace

from flytrack_v3 import portable
from flytrack_v3.train import sha256

from scripts.v3.deployment_matrix import (
    cells,
    check_external,
    require_retry_notice,
    scenario_hashes,
)
from scripts.v3.deployment_r2 import VIEWS, check_manifest, protocol_files
from scripts.v3.registry import read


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


def registered_attempt(args):
    """Check the external host before reading artifacts or creating outputs."""
    origin = os.environ.pop("FLYTRACK_V3_BATCH_ORIGIN", None)
    check_external(SimpleNamespace(engine="gazebo", gazebo_after_notice=origin))
    expected = os.environ.pop("FLYTRACK_V3_BATCH_PROTOCOL", None)
    if not expected:
        raise PermissionError("a registered deployment batch is required")
    cfg, _ = protocol_files(expected)
    out, actor = args.out.resolve(), args.artifact.resolve()
    table = check_manifest(actor.parent.parent, cfg, expected)
    card = portable.inspect(actor)
    seed = card["provenance"]["train_seed"]
    if (
        actor.name != f"s{seed}"
        or actor.parent.name != card["variant"]
        or seed != cfg["deployment"]["train_seed"]
        or card["variant"] not in cfg["deployment"]["actors"]
        or args.compact is None
        or sha256(args.compact) != table["compact"]
        or args.seconds != cfg["episode_seconds"]
    ):
        raise ValueError("cell disagrees with the registered deployment")
    # Validate this exact attempt against its parent matrix and initial or retry seed.
    if len(out.parents) < 6:
        raise ValueError("missing deployment matrix")
    batch = out.parents[5]
    meta = read(batch / "matrix.json")
    started = read(out.parent / "started.json")
    audit = SimpleNamespace(
        engine="gazebo", gazebo_retry=os.environ.pop("FLYTRACK_V3_BATCH_RETRY", None)
    )
    if (
        out.name != "data"
        or meta["engine"] != "gazebo"
        or meta["protocol"] != expected
        or meta["world_version"] != portable.WORLD_VERSION
        or meta["schema_version"] != portable.SCHEMA
        or meta["occlusion_view"] != VIEWS["gazebo"]
        or meta["actors"] != sha256(actor.parent.parent / "deployment.json")
        or meta["scenarios"] != scenario_hashes(cfg)
        or meta["compact"] != table["compact"]
        or meta["clock_ms"] != args.clock_ms
        or meta["policy_cpu"] != args.policy_cpu
        or (started["base"], started["count"]) != (args.base, args.episodes)
        or args.narrow is not None
    ):
        raise ValueError("cell has no matching batch attempt")
    for cell in cells(cfg, "gazebo"):
        if batch / cell.path != out.parent.parent or (
            cell.variant,
            cell.world,
            cell.scenario,
            cell.motion,
        ) != (card["variant"], args.world, args.scenario, args.motion):
            continue
        attempt = out.parent.name
        require_retry_notice(audit, cell, attempt)
        index = args.base - cell.base
        if (attempt == "initial" and index == 0 and args.episodes == cell.episodes) or (
            attempt == f"retry-{index}" and args.episodes == 1 and 0 <= index < cell.episodes
        ):
            break
    else:
        raise ValueError("unregistered deployment cell or seed")
    return out, actor, card, actor / "sensor_contract.json"


def run(args):
    out, actor, card, contract = registered_attempt(args)
    card_path = actor / "model_card.json"
    seed = card["provenance"]["train_seed"]
    if not contract.exists() or args.episodes <= 0 or args.seconds <= 0:
        raise ValueError("Missing contract or invalid horizon")
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env.update(
        GZ_PARTITION=f"flytrack-v3-{os.getpid()}",
        GZ_IP="127.0.0.1",
        FLYTRACK_V3_WORLD_VERSION=portable.WORLD_VERSION,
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
        "schema_version": portable.SCHEMA,
        "world_version": portable.WORLD_VERSION,
        "occlusion_view": VIEWS["gazebo"],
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
