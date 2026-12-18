"""Run the pre-registered 2D or Gazebo matrix one cell at a time.

Only absent or incomplete infrastructure samples are retried. Keep the initial
record even after a successful retry. Never select by outcome or latency.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import torch
from flytrack_v3.train import sha256

from scripts.v3.checks import matches
from scripts.v3.deployment_r2 import VIEWS, check_manifest, inventory, protocol_files
from scripts.v3.registry import ROOT, read, write_new


@dataclass(frozen=True)
class Cell:
    purpose: str
    variant: str
    world: str
    motion: str
    scenario: str
    base: int
    episodes: int

    @property
    def path(self):
        return Path(self.purpose, self.variant, self.world, self.motion + "-" + self.scenario)


def cells(cfg, engine):
    if engine not in ("planar", "gazebo"):
        raise ValueError("unknown backend")
    d = cfg["deployment"]
    seeds = cfg["episode_seeds"]
    base = seeds["deployment"] + d["train_seed"] * seeds["stride"]
    p = d["pairing"]
    latency = d["latency"]
    n = p["episodes_per_cell"]
    if (
        n * len(cfg["motions"]) * len(cfg["scenarios"]) != d["episodes_per_actor_world"]
        or p["offset"] + n > latency["offset"]
        or latency["offset"] + latency["episodes"] > seeds["stride"]
        or d["retry"] != "infrastructure_only_once_same_seeds"
    ):
        raise ValueError("inconsistent deployment matrix")
    for v, w in product(d["actors"], d["worlds"]):
        for m, c in product(cfg["motions"], cfg["scenarios"]):
            yield Cell("pair", v, w, m, c, base + p["offset"], n)
    if engine == "gazebo":
        for v, w in product(d["actors"], d["worlds"]):
            yield Cell(
                "latency",
                v,
                w,
                latency["motion"],
                latency["scenario"],
                base + latency["offset"],
                latency["episodes"],
            )


def read_rows(path):
    if not path.is_file():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            if line.endswith("\n"):
                rows.append(json.loads(line))
    return rows


def infrastructure(row, engine, cell, cfg):
    """Valid low scores, slow commands, contacts and losses are never retried."""
    if row is None:
        return "missing completed row"
    if engine == "planar":
        return None
    if not row["valid_episode"] or row["reason"] != "scenario_complete":
        return "incomplete truth recording"
    coverage = cfg["deployment"]["min_sample_coverage"]
    if not math.isfinite(row["sample_coverage"]) or row["sample_coverage"] < coverage:
        return "insufficient truth coverage"
    if cell.purpose == "latency":
        traces = row["causal_wall_trace_samples"]
        invalid = row["causal_wall_invalid_traces"]
        if not 0 <= invalid <= traces:
            raise ValueError("impossible timing counts")
        observed = max(traces, row.get("inference_wall_samples", 0))
        if not traces or (traces - invalid) / observed < coverage:
            return "incomplete clock-domain evidence"
    return None


def inspect_attempt(path, cell, engine, cfg, card, base, count, compact):
    rows = read_rows(path / "episodes.jsonl")
    if len(rows) > count:
        raise ValueError("too many episodes")
    if not rows:
        return []
    seed = cfg["deployment"]["train_seed"]
    seconds = cfg["episode_seconds"]
    if engine == "gazebo":
        launch = read(path / "launch.json")
        matches(launch, card=card, variant=cell.variant, training_seed=seed, compact=compact)
        if cfg.get("schema_version") == 2:
            matches(
                launch,
                occlusion_view=VIEWS[engine],
                schema_version=2,
                world_version=cfg["world_version"],
            )
        matches(
            launch["arguments"],
            world=cell.world,
            scenario=cell.scenario,
            motion=cell.motion,
            base=base,
            episodes=count,
            seconds=seconds,
        )
    else:
        if not (path / "manifest.json").is_file():
            return []
        meta = read(path / "manifest.json")
        if cfg.get("schema_version") == 2:
            matches(
                meta,
                occlusion_view=VIEWS[engine],
                schema_version=2,
                world_version=cfg["world_version"],
            )
        matches(
            meta,
            base=base,
            count=count,
            variant=cell.variant,
            world=cell.world,
            target_motion=cell.motion,
            scenario=cell.scenario,
            seed=seed,
            seconds=seconds,
            model_card_sha256=card,
            compact=compact,
            episodes=sha256(path / "episodes.jsonl"),
        )
    for i, row in enumerate(rows):
        matches(
            row,
            model_card_sha256=card,
            episode_id=i,
            variant=cell.variant,
            seed=seed,
            scenario=cell.scenario,
            target_motion=cell.motion,
            environment_seed=base + i,
            duration_s=seconds,
        )
        if engine == "planar":
            matches(row, world=cell.world)
    return rows


def first_valid(path, cell, engine, cfg, card, compact, launch=None):
    """Replay the same decision rule during execution and offline rechecking."""

    def obtain(name, base, n):
        folder = path / name
        if launch is not None:
            launch(folder, base, n)
        if not folder.is_dir():
            raise ValueError("missing attempt record")
        data = folder / "data"
        return inspect_attempt(data, cell, engine, cfg, card, base, n, compact)

    rows = obtain("initial", cell.base, cell.episodes)
    decisions = []
    for i in range(cell.episodes):
        row = rows[i] if i < len(rows) else None
        problem = infrastructure(row, engine, cell, cfg)
        name = "initial"
        index = i
        if problem:
            name = f"retry-{i}"
            retried = obtain(name, cell.base + i, 1)
            row = retried[0] if retried else None
            index = 0
        elif (path / f"retry-{i}").exists():
            raise ValueError("retry of valid episode")
        error = infrastructure(row, engine, cell, cfg)
        decisions.append(
            dict(
                environment_seed=cell.base + i,
                retry_reason=problem,
                attempt=name,
                episode_id=index,
                unavailable=error,
            )
        )
    if {p.name for p in path.iterdir() if p.is_dir()} != {
        "initial",
        *[r["attempt"] for r in decisions],
    }:
        raise ValueError("unaccounted attempt directory")
    return decisions


def command(args, cfg, cell, folder, base, n):
    model = args.actors / cell.variant / f"s{cfg['deployment']['train_seed']}"
    module = "scripts.v3.gazebo_cell" if args.engine == "gazebo" else "scripts.v3.planar"
    cmd = [
        sys.executable,
        "-u",
        "-m",
        module,
        "--out",
        str(folder / "data"),
        "--artifact",
        str(model),
        "--compact",
        str(args.compact),
        "--world",
        cell.world,
        "--motion",
        cell.motion,
        "--scenario",
        cell.scenario,
        "--episodes",
        str(n),
        "--base",
        str(base),
        "--seconds",
        str(cfg["episode_seconds"]),
    ]
    if args.engine == "gazebo":
        timeout = n * cfg["episode_seconds"] * 6 + 240
        cmd.extend(["--clock-ms", str(args.clock_ms), "--timeout", str(timeout)])
        if args.policy_cpu is not None:
            cmd.extend(["--policy-cpu", str(args.policy_cpu)])
    return cmd


def check_external(args, *, boot_id=Path("/proc/sys/kernel/random/boot_id")):
    """Require an authorized external host and a different Linux boot for formal Gazebo.

    The operator supplies the local boot digest for this invocation. Neither
    the operator host nor any permission is saved to the reusable matrix header.
    """
    origin = getattr(args, "gazebo_after_notice", None)
    retry = getattr(args, "gazebo_retry", None)
    if args.engine != "gazebo":
        if origin is not None or retry is not None:
            raise ValueError("Gazebo host options do not apply to planar runs")
        return
    if not origin or not re.fullmatch("[0-9a-f]{64}", origin):
        raise PermissionError(
            "Notify the user if this external host lacks authorization. Supply the local "
            "controller boot digest for the authorized host with --authorized-cloud-origin."
        )
    actual = sha256(boot_id)
    if actual == origin:
        raise PermissionError("No formal Gazebo on the local controller or its containers")
    if os.environ.get("FLYTRACK_CLOCK_DOMAIN") != actual:
        raise ValueError("Gazebo sensor clock domain differs from the executing host")


def require_retry_notice(args, cell, attempt):
    """Require a named infrastructure retry. Never repeat valid results."""
    if args.engine != "gazebo" or attempt == "initial":
        return
    key = str(cell.path / attempt)
    if getattr(args, "gazebo_retry", None) != key:
        raise PermissionError(
            f"Gazebo retry pending for {key}. Check host authorization and name "
            "this single infrastructure attempt with --gazebo-retry."
        )


def execute(args, cfg, cell, folder, base, n):
    if folder.exists():
        if not (folder / "finished.json").exists() and not args.continue_interrupted:
            raise ValueError(f"inspect interrupted attempt before continuing: {folder}")
        return
    require_retry_notice(args, cell, folder.name)
    check_external(args)
    cmd = command(args, cfg, cell, folder, base, n)
    folder.mkdir(exist_ok=False)
    write_new(folder / "started.json", dict(base=base, count=n, unix_s=time.time()))
    start = time.monotonic()
    with (folder / "runner.log").open("x") as stream:
        env = dict(os.environ)
        if args.engine == "gazebo":
            # Never store approval in the reusable matrix header or invocation log.
            env["FLYTRACK_V3_BATCH_ORIGIN"] = args.gazebo_after_notice
            env["FLYTRACK_V3_BATCH_PROTOCOL"] = args.expected
            env["FLYTRACK_V3_BATCH_RETRY"] = getattr(args, "gazebo_retry", None) or ""
        job = subprocess.run(
            cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
        )
    write_new(
        folder / "finished.json", dict(exit_code=job.returncode, seconds=time.monotonic() - start)
    )
    print(
        "ATTEMPT",
        cell.path,
        folder.name,
        job.returncode,
        round(time.monotonic() - start, 1),
        flush=True,
    )


def attempt_hashes(path):
    return {p.name: inventory(p) for p in sorted(path.iterdir()) if p.is_dir()}


def check_cell(path, cell, engine, cfg, card, compact):
    summary = read(path / "result.json")
    decisions = first_valid(path, cell, engine, cfg, card, compact)
    matches(
        summary,
        cell=asdict(cell),
        engine=engine,
        card=card,
        decisions=decisions,
        files=attempt_hashes(path),
    )
    return decisions


def scenario_hashes(cfg, root=ROOT):
    """Pin the four input files on Docker and on relocatable ROS installations."""
    if cfg.get("schema_version") == 2:
        registered = cfg["scenario_sha256"]
    else:  # Offline audit of the historical file list only.
        manifest = root / cfg["source"]["files"]
        if sha256(manifest) != cfg["source"]["files_sha256"]:
            raise ValueError("changed study source manifest")
        registered = read(manifest)
    hashes = {}
    for scenario in cfg["scenarios"]:
        rel = f"configs/scenarios/{scenario}.yaml"
        digest = sha256(root / rel)
        if registered.get(rel) != digest:
            raise ValueError(f"changed scenario: {scenario}")
        hashes[rel] = digest
    return hashes


def run(args):
    check_external(args)
    limit = getattr(args, "max_new_cells", None)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("a batch must allow at least one new cell")
    cfg, _ = protocol_files(args.expected)
    manifest = check_manifest(args.actors, cfg, args.expected, True)
    binary = sha256(args.compact)
    if binary != manifest["compact"]:
        raise ValueError("unverified CPU kernel")
    cards = {a["variant"]: a["files"]["model_card.json"] for a in manifest["actors"]}
    env = {}
    if args.engine == "gazebo":
        os.environ["FLYTRACK_V3_COMMAND_LOG"] = "1"
        os.environ["FLYTRACK_V3_CONFIG_DIR"] = str(ROOT / "configs")
        names = (
            "LP_NUM_THREADS",
            "EGL_PLATFORM",
            "LIBGL_ALWAYS_SOFTWARE",
            "MESA_GLTHREAD",
            "vblank_mode",
            "ROS_DISTRO",
            "RMW_IMPLEMENTATION",
            "FLYTRACK_V3_COMMAND_LOG",
            "FLYTRACK_V3_DIRECT_CLOCK",
            "FLYTRACK_V3_SENSOR_CPU",
            "FLYTRACK_V3_PHASE_MS",
            "FLYTRACK_V3_SENSOR_WAIT_MS",
            "FLYTRACK_SIM_NICE",
            "MESA_NO_ERROR",
        )
        env = {k: os.environ.get(k) for k in names}
    data = dict(
        protocol=args.expected,
        occlusion_view=VIEWS[args.engine],
        schema_version=cfg.get("schema_version"),
        world_version=cfg.get("world_version"),
        engine=args.engine,
        compact=binary,
        policy_cpu=args.policy_cpu,
        clock_ms=args.clock_ms if args.engine == "gazebo" else None,
        cards=cards,
        seal=manifest["seal"],
        environment=env,
        runner=sha256(__file__),
        scenarios=scenario_hashes(cfg),
        torch=str(torch.__version__),
        python=platform.python_version(),
        arch=platform.machine(),
        actors=sha256(args.actors / "deployment.json"),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    header = args.out / "matrix.json"
    if not header.exists():
        write_new(header, data)
    if read(header) != data:
        raise ValueError("deployment settings changed")
    results = {}
    missing = 0
    new_cells = 0
    for cell in cells(cfg, args.engine):
        path = args.out / cell.path
        card = cards[cell.variant]
        dest = path / "result.json"
        if not dest.exists():
            # A budget boundary may only defer the next cell in the fixed order.
            # Recheck all preceding evidence on resume and never seal a partial batch.
            if limit is not None and new_cells >= limit:
                print("PAUSED", args.engine, len(results), "NEXT", cell.path, flush=True)
                return 3
            path.mkdir(parents=True, exist_ok=True)

            def start(folder, base, n, cell=cell):
                execute(args, cfg, cell, folder, base, n)

            selection = first_valid(path, cell, args.engine, cfg, card, binary, start)
            write_new(
                dest,
                dict(
                    cell=asdict(cell),
                    engine=args.engine,
                    card=card,
                    decisions=selection,
                    files=attempt_hashes(path),
                ),
            )
            new_cells += 1
        records = check_cell(path, cell, args.engine, cfg, card, binary)
        missing += sum(bool(x["unavailable"]) for x in records)
        results[str(cell.path)] = sha256(dest)
        print("RECORDED", cell.path, len(records), missing, flush=True)
    final = dict(matrix=sha256(header), results=results, unavailable=missing)
    marker = args.out / "index.json"
    if not marker.exists():
        write_new(marker, final)
    if read(marker) != final:
        raise ValueError("recorded result differs from prior pass")
    print("FINISHED", args.engine, len(results), missing, sha256(marker))
    return int(missing > 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("actors", "out", "compact"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--engine", choices=["planar", "gazebo"], required=True)
    p.add_argument("--policy-cpu", type=int)
    p.add_argument("--clock-ms", type=int, choices=[1, 2, 5, 10], default=10)
    p.add_argument("--continue-interrupted", action="store_true")
    p.add_argument(
        "--max-new-cells",
        type=int,
        help="pause before the next unrecorded cell after completing this many (exit 3)",
    )
    p.add_argument(
        "--gazebo-after-notice",
        "--authorized-cloud-origin",
        metavar="LOCAL_BOOT_SHA256",
        help="local controller boot digest for this user-authorized external host",
    )
    p.add_argument(
        "--gazebo-retry",
        metavar="CELL/RETRY",
        help="name one permitted infrastructure retry on the authorized host",
    )
    raise SystemExit(run(p.parse_args()))
