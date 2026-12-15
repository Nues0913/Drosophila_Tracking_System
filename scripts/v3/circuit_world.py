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
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    PLASTIC,
    SPEED,
    STEER,
    changes,
    fingerprint,
    frozen_fingerprint,
)
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.diagnostics import DiagnosticWorld, Recorder
from flytrack_v3.world import WORLD_VERSION

from scripts.v2.evaluate_v2 import scenario_configs
from scripts.v3.circuit_io import ROOT, write_new

DEV = ROOT / "configs/v3/circuit_dev.yaml"
SPEED_VARIANT = "VO2-speed-study"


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


def evaluation_identity(circuit, speed_study=None, *, record=None):
    """A changed readout can never be reported as a three-vector circuit."""
    p = circuit.policy
    core = changes(p)
    dynamics = fingerprint(core)
    frozen = frozen_fingerprint(p)
    if speed_study is None:
        if record is not None and "wave2" in record["identity"].get("config", {}):
            from scripts.v3.wave2_bias import active, evaluation_key

            if active(record):
                return evaluation_key(circuit, record)
        if frozen != circuit.initial_frozen:
            raise ValueError("non-core change in ordinary circuit evaluation")
        variant = p.variant
        if record is not None:
            ident = record["identity"]
            if (
                record["dynamics"] != dynamics
                or ident["frozen"] != frozen
                or ident["variant"] != p.variant
                or ident["seed"] != p.config.init_seed
                or ident["parent"] != circuit.parent_digest
            ):
                raise ValueError("evaluation evidence from a different circuit")
        if dynamics != circuit.initial_dynamics or record is not None:
            variant = p.variant + "-development"
            if (
                record is not None
                and record.get("step") == 306
                and record["identity"].get("algorithm") == "circuit-recurrent-ppo"
                and record["identity"].get("retention") is not None
            ):
                from scripts.v3.circuit_export import completed

                completed(record)
                variant = p.variant[:-1] + "3"
        return dict(variant=variant, dynamics=dynamics)

    card = speed_study
    info = card["identity"]
    name = "readout.speed_weight"
    speed = p.readout.speed_weight
    joint = fingerprint({**core, name: speed})
    if (
        p.variant != "VO2"
        or p.config.init_seed != 1
        or info["algorithm"] != "circuit-ppo-speed-comparison"
        or info["extra"] != name
        or card["step"] != 306
        or info["frozen"] != circuit.initial_frozen
        or frozen == circuit.initial_frozen
        or frozen != card["audit"]["actual_nonvector_hash"]
        or dynamics == circuit.initial_dynamics
        or dynamics != card["audit"]["neutral"]["dynamics"]
        or speed.shape != (2,)
        or joint != card["dynamics"]
    ):
        raise ValueError("expected the joint Eq. 10 PPO endpoint")
    return dict(
        variant=SPEED_VARIANT,
        dynamics=joint,
        intervention_only=True,
        study_vectors=card["vectors"],
        control_vectors=info["control"],
    )


@torch.no_grad()
def evaluate(
    actor,
    out,
    world,
    motion,
    names,
    n,
    offset,
    revision,
    *,
    split="development",
    trace=False,
    speed_study=None,
    record=None,
    weights=None,
    backend="torch",
):
    disable_tf32()
    if split not in ("development", "mechanism") or len(set(names)) != len(names):
        raise ValueError("use unique development cases")
    if not revision or len(revision) != 40 or set(revision) - set("0123456789abcdef"):
        raise ValueError("provide the actual V3 snapshot revision")
    cfg, _ = settings()
    c = actor.circuit
    p = c.policy
    if speed_study is not None and (
        (split, n, offset) != ("development", 64, 1000) or list(names) != cfg["scenarios"]
    ):
        raise ValueError("unregistered speed comparison grid")
    key = evaluation_identity(c, speed_study, record=record)
    if key["variant"] == p.variant[:-1] + "3":
        from scripts.v3.circuit_export import verify_endpoint

        if weights is None:
            raise ValueError("missing completed PPO checkpoint")
        verify_endpoint(weights, record)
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
    if key != evaluation_identity(c, speed_study, record=record):
        raise ValueError("circuit changed during evaluation")
    records = to_records(
        result,
        rows,
        run_id=split,
        variant=key["variant"],
        train_seed=p.config.init_seed,
        world=world,
        motion=motion,
        artifact_sha256=key["dynamics"],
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
        world_version=WORLD_VERSION,
        frozen_version=FROZEN_VERSION,
        backend=backend,
        # For the registered cell-type study this is the verified common hash with
        # original bias restored. bias_audit separately binds the actual hash.
        frozen=key["bias_audit"]["restored"] if "bias_audit" in key else frozen_fingerprint(p),
        vectors=record["vectors"] if record is not None else None,
        split=split,
        world=world,
        motion=motion,
        n=n,
        offset=offset,
        **key,
        parent_variant=p.variant,
        seed=p.config.init_seed,
        parent=c.parent_digest,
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
