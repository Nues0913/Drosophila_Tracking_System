"""Make an offline, checksummed V3 circuit bundle and verify the exact inference path."""

import argparse
import json
import shutil
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import (
    PLASTIC,
    PRIMARY,
    SPEED,
    STEER,
    changes,
    fingerprint,
    frozen_fingerprint,
    load_circuit,
)
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.narrow import NarrowInference
from flytrack_v3.portable import (
    ARCHITECTURE,
    BASE,
    SCHEMA,
    base_path,
    expected,
    load_bundle,
)

from scripts.v3.circuit_audit import REGISTRY, audit, identical, stimulus
from scripts.v3.circuit_factor import checkpoint
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_gate import verify_qualification
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_stability import quiet


def completed(record):
    """Partial PPO snapshots are restart points only, including critic warmup."""
    if record["identity"].get("algorithm") != "circuit-recurrent-ppo":
        raise ValueError("incomplete or unverified PPO actor")
    check_training_endpoint(record)


def check_training_endpoint(record):
    """Shared receipt checks only. Matching a training budget does not grant export."""
    identity = record["identity"]
    if not record["audit"].get("neutral", {}).get("eligible"):
        raise ValueError("missing signed 64-second resting-state evidence")
    if (
        record.get("step") != 306
        or record.get("env_steps") != 256 * 4 * 32 * 306
        or identity["config"].get("total_env_steps") != record["env_steps"]
        or record["audit"]["neutral"].get("dynamics") != record["dynamics"]
        or record["audit"]["neutral"].get("frozen") != identity.get("frozen")
        or not record["audit"]["neutral"].get("finite_64s")
        or not record["audit"].get("signed_graph_unchanged")
        or record["step"] != identity["config"]["updates"]
        or record.get("actor_steps", 0) < 1
        or record["dynamics"] == identity["original"]
        or not record.get("privilege_check", {}).get("privileged_removed")
        or record["privilege_check"]["action_error"] != 0
        or record["stage1_replay"]["restoration_error"] != 0
        or record["replay"]["restoration_error"] != 0
    ):
        raise ValueError("incomplete or unverified PPO actor")
    verify_qualification(identity)


def verify_endpoint(folder, record):
    """Verify both artifacts before assigning a completed PPO identity."""
    from scripts.v3.circuit_ppo import verify_checkpoint

    completed(record)
    verify_checkpoint(checkpoint(folder, record), record, record["identity"])


@torch.no_grad()
def compare_export(circuit, runtime):
    current = circuit.initial_state(1, "cpu")
    separate = runtime.initial_state(1, "cpu")
    rng = torch.Generator().manual_seed(381070)
    identical(current, separate)
    for tick in range(32):
        if tick == 16:
            current = circuit.initial_state(1, "cpu")
            separate = runtime.initial_state(1, "cpu")
        obs = stimulus(circuit, rng, tick)
        absent = tick >= 16
        if absent:
            obs = dict(vision=obs["vision"], odor=obs["odor"], valid=obs["valid"][:, :3])
        command, current, rates = circuit(obs, current)
        observed, separate, activity = runtime(obs, separate)
        identical(observed, command)
        identical(current, separate)
        identical(activity.index_select(1, circuit.policy.readout.node_indices), rates)
    return dict(steps=32, reset_step=16, missing_wind_steps=16, exact=True)


def fixed_verified(circuit, record, models, weights, main=None):
    """Check the registered conflict endpoint independently of the legacy export path."""
    from scripts.v3.fixed_train import audit_ppo

    identity = record["identity"]
    variant, seed = circuit.policy.variant, circuit.policy.config.init_seed
    if (
        variant not in PRIMARY
        or (variant == "VO2") != (main is None)
        or identity["variant"] != variant
        or identity["seed"] != seed
        or identity.get("config", {}).get("wave2", {}).get("arm") != "conflict"
    ):
        raise ValueError("need a registered conflict endpoint and its correct primary reference")
    check_training_endpoint(record)
    if record != audit_ppo(weights, models, variant, seed, 306):
        raise ValueError("checkpoint and model card disagree")
    if main is not None:
        primary = audit_ppo(main, models, "VO2", seed, 306)
        match = dict(
            checkpoint=primary["checkpoint"],
            vectors=primary["vectors"],
            model_card=file_sha256(main / "model_card.json"),
        )
        if identity.get("matched_main") != match:
            raise ValueError("wrong matched main for this modality")
    if (
        fingerprint(changes(circuit.policy)) != record["dynamics"]
        or circuit.initial_frozen != frozen_fingerprint(circuit.policy)
        or circuit.parent_digest != identity["parent"]
    ):
        raise ValueError("export circuit differs from training evidence")


def exported(root, circuit, record, models, weights, *, fixed=False, main=None):
    if fixed:
        fixed_verified(circuit, record, models, weights, main)
    else:
        if main is not None:
            raise ValueError("a paired main requires the registered export path")
        completed(record)
    p = circuit.policy
    seed, parent = p.config.init_seed, p.variant
    src = Path(models) / parent / f"seed_{seed}" / "stage2/final"
    prefix = root / base_path(parent, seed)
    prefix.mkdir(parents=True)
    for name in BASE:
        shutil.copyfile(src / name, prefix / name)
    shutil.copyfile(REGISTRY, root / "backbones.json")
    shutil.copyfile(src / "sensor_contract.json", root / "sensor_contract.json")
    shutil.copyfile(weights / "vectors.pt", root / "vectors.pt")
    info = dict(
        spec_version="v3",
        schema_version=SCHEMA,
        world_version=record["identity"]["world_version"],
        frozen_version=record["identity"]["frozen_version"],
        architecture=ARCHITECTURE,
        variant=parent[:-1] + "3",
        turn=STEER,
        speed=SPEED,
        parameters=list(PLASTIC),
        frozen=frozen_fingerprint(p),
        dynamics=fingerprint(changes(p)),
        vectors=record["vectors"],
        provenance=dict(
            parent_variant=parent,
            train_seed=seed,
            parent=circuit.parent_digest,
            step=record["step"],
            revision=record["identity"]["revision"],
            fit_card=file_sha256(weights / "model_card.json"),
        ),
    )
    write_new(root / "model_card.json", info)
    sums = "".join(
        f"{file_sha256(root / name)}  {name}\n" for name in sorted(expected(parent, seed))
    )
    (root / "SHA256SUMS").write_bytes(sums.encode())


@torch.no_grad()
def export(args):
    disable_tf32()
    torch.set_num_threads(1)
    if args.out.exists() or args.report.exists():
        raise FileExistsError("use a fresh directory and report")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NarrowInference(args.narrow) if args.narrow else nullcontext():
        c = load_circuit(args.models, REGISTRY, args.parent, args.seed)
        info = restore_vectors(c, args.vectors)
        fixed = getattr(args, "fixed_conflict", False)
        main = getattr(args, "match_main", None)
        if not fixed:
            verify_endpoint(args.vectors, info)
        reference = audit(c)
        rest = quiet(c)
        if not rest["eligible"]:
            raise ValueError("quiet-state test failed")
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            root = Path(tmp) / "circuit"
            exported(root, c, info, args.models, args.vectors, fixed=fixed, main=main)
            runtime, contract, card = load_bundle(root, offline=True)
            if contract.sha256() != c.contract.sha256() or audit(runtime.circuit) != reference:
                raise ValueError("export audit changed")
            verification = compare_export(c, runtime)
            report = dict(
                purpose="fixed conflict reload" if fixed else "offline development verification",
                checkpoint=info["checkpoint"],
                matched_main=info["identity"].get("matched_main"),
                deployment_registered=False,
                revision=args.revision,
                bundle=file_sha256(root / "SHA256SUMS"),
                model=card,
                quiet=rest,
                audit=reference,
                reload=verification,
            )
            root.rename(args.out)
    write_new(args.report, report)
    print("OFFLINE", report["bundle"], json.dumps(verification))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("models", "vectors", "out", "report"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--narrow", type=Path)
    parser.add_argument("--fixed-conflict", action="store_true")
    parser.add_argument("--match-main", type=Path)
    parser.add_argument("--parent", choices=PRIMARY, default="VO2")
    parser.add_argument("--seed", type=int, default=1)
    export(parser.parse_args())
