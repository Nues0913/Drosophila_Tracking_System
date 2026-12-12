"""Independent, non-formal circuit experiments on the two original V2 worlds."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import yaml
from flytrack_core.contracts import file_sha256
from flytrack_v2.eval.runner import json_line, run_episodes, to_records
from flytrack_v2.world.wind import WindConfig
from flytrack_v3.circuit import PLASTIC, SPEED, STEER, changes, fingerprint
from flytrack_v3.diagnostics import DiagnosticWorld, Recorder

from scripts.v2.evaluate_v2 import scenario_configs
from scripts.v3.circuit_io import ROOT, write_new

DEV = ROOT / "configs/v3/circuit_dev.yaml"


def settings():
    cfg = yaml.safe_load(DEV.read_text())
    parent = ROOT / cfg["parent"]
    if (
        cfg["status"] != "development"
        or cfg["study"] != "circuit"
        or cfg["trainable"] != list(PLASTIC)
        or cfg["readout"] != dict(turn=list(STEER), speed=list(SPEED), frozen=True)
        or file_sha256(parent) != cfg["parent_sha256"]
        or set(cfg["episode_seeds"]) != {"stride", "development", "collect", "mechanism"}
        or (cfg["episode_seconds"], cfg["dt_s"]) != (60, 0.05)
    ):
        raise ValueError("unexpected development protocol")
    return cfg, yaml.safe_load(parent.read_text())


def episode_numbers(cfg, split, seed, offset, n):
    ranges = cfg["episode_seeds"]
    stride = ranges["stride"]
    if (
        split not in ("collect", "development", "mechanism")
        or seed not in cfg["train_seeds"]
        or n < 1
        or offset < 0
        or offset + n > stride
    ):
        raise ValueError("invalid or overlapping development block")
    first = ranges[split] + stride * seed + offset
    return list(range(first, first + n))


def simulation(contract, world, motion, labels, device):
    cfg, parent = settings()
    if (
        world not in cfg["worlds"]
        or not set(labels) <= set(cfg["scenarios"])
        or not labels
        or (motion not in cfg["motions"] and motion != cfg["motions"])
    ):
        raise ValueError("invalid development scenarios")
    return DiagnosticWorld(
        contract,
        num_envs=len(labels),
        scenarios=labels,
        options=dict(
            episode_seconds=60, target_motion=motion, plume_model="puff", domain_randomization=False
        ),
        scenario_configs=scenario_configs(cfg["noise_scale"], parent),
        device=device,
        reward="track_v2",
        occlusion_view="hide_target",
        wind=WindConfig(speed_m_s=parent["tuning"]["wind_speed_m_s"]) if world == "wind" else None,
    )


def summary(records):
    output = {}
    for case in sorted({row["scenario"] for row in records}):
        rows = [r for r in records if r["scenario"] == case]
        n = len(rows)
        output[case] = dict(
            n=n,
            success=sum(r["success"] for r in rows),
            collision=sum(r["collision"] for r in rows),
            contact={
                k: sum(r["contact"] == k for r in rows)
                for k in sorted({r["contact"] for r in rows})
            },
            miss=sum(not r["collision"] and not r["success"] for r in rows),
            tracked=sum(r["tracking_fraction"] for r in rows) / n,
            fixed=sum(r["fixed_window_tracking"] for r in rows) / n
            if case == "occlusion"
            else None,
        )
    return output


@torch.no_grad()
def evaluate(
    actor, out, world, motion, names, n, offset, revision, *, split="development", trace=False
):
    if split not in ("development", "mechanism") or len(set(names)) != len(names):
        raise ValueError("use unique development cases")
    if not revision or len(revision) != 40 or set(revision) - set("0123456789abcdef"):
        raise ValueError("provide the actual V3 snapshot revision")
    cfg, _ = settings()
    c = actor.circuit
    p = c.policy
    start = time.monotonic()
    rows = [
        dict(scenario=name, noise_scale=cfg["noise_scale"] if name == "noise" else None)
        for name in names
        for _ in range(n)
    ]
    seeds = episode_numbers(cfg, split, p.config.init_seed, offset, n) * len(names)
    sim = simulation(c.contract, world, motion, [r["scenario"] for r in rows], p.log_std.device)
    recorder = Recorder(sim, actor)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    result = run_episodes(recorder, actor, seeds, 1200, snapshot_step=160)
    dynamics = fingerprint(changes(p))
    variant = p.variant if dynamics == c.initial_dynamics else p.variant[:-1] + "3"
    records = to_records(
        result,
        rows,
        run_id=split,
        variant=variant,
        train_seed=p.config.init_seed,
        world=world,
        motion=motion,
        artifact_sha256=dynamics,
        commit=revision,
    )
    data = recorder.finish(records)
    if len(records) != n * len(names) or [r["episode_seed"] for r in records] != seeds:
        raise ValueError("evaluation order changed")
    for row in records:
        if (row["collision"] or row["steps"] != 1200) and row["success"]:
            raise ValueError("invalid episode success")
    elapsed = time.monotonic() - start
    if trace:
        torch.save(data, out / "trace.pt")
    record_file = out / "episodes.jsonl"
    record_file.write_text("".join(json_line(r) for r in records))
    meta = dict(
        split=split,
        world=world,
        motion=motion,
        n=n,
        offset=offset,
        variant=variant,
        parent_variant=p.variant,
        seed=p.config.init_seed,
        parent=c.parent_digest,
        dynamics=dynamics,
        seconds=elapsed,
        summary=summary(records),
        revision=revision,
        protocol=file_sha256(DEV),
        episodes=file_sha256(record_file),
        trace=file_sha256(out / "trace.pt") if trace else None,
        device=str(p.log_std.device),
        torch=str(torch.__version__),
    )
    write_new(out / "manifest.json", meta)
    print("DEVELOPMENT", world, motion, round(elapsed, 2), json.dumps(meta["summary"]), flush=True)
    return records
