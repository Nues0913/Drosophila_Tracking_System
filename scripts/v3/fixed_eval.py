"""Evaluate the locked five-seed matrix. No training or model selection here.

Certification is local and requires the full optimizer snapshot. The worker
needs only the certified model card, neural parameters and frozen backbone.
The rollout observer never feeds the policy or its recurrent state.
"""

from __future__ import annotations

import argparse
import re
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.eval.runner import (
    ObservationAblation,
    SpeedClamp,
    V1Actor,
    V2Actor,
    json_line,
    jsonable,
    rotate_wind,
    run_episodes,
    swap_odor,
    to_records,
)
from flytrack_v3.circuit import (
    PRIMARY,
    STRUCTURAL,
    CircuitActor,
    changes,
    fingerprint,
    frozen_fingerprint,
    load_circuit,
)
from flytrack_v3.deterministic import MatchedInference, disable_tf32
from flytrack_v3.diagnostics import Recorder

from scripts.v2.evaluate_v2 import load_v1_artifact
from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_compare import range_outcome
from scripts.v3.circuit_export import check_training_endpoint
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import ROOT, read, write_file, write_new
from scripts.v3.circuit_world import settings, simulation, summary
from scripts.v3.fixed_train import SPEC_HASH, audit_ppo, registration
from scripts.v3.gru_mechanism import load_pair
from scripts.v3.heading_braking import drift

V1 = ROOT / "configs/v3/fixed_v1.json"
V1_HASH = "d837e23be09417289226e2dc34b300efc8bd4e8934d8235319ad679dd6dbfa7b"
PARENT = {v[:-1] + "3": v for v in PRIMARY + STRUCTURAL}
CONTROLS = ("VO2", "GRU2", "VO-late")
E1 = ("occlusion_baseline", "swap_odor", "rotate_wind")
MATRIX = "fixed-conflict-matrix-v1"


def episode_seeds(seed, cohort="formal"):
    spec = registration()
    if (
        type(seed) is not int
        or seed not in spec["train_seeds"]
        or cohort not in ("formal", "intervention", "deployment")
    ):
        raise ValueError("unknown seed or cohort")
    ranges = spec["episode_seeds"]
    start = ranges[cohort] + ranges["stride"] * seed
    return list(range(start, start + spec["episodes_per_cell"]))


def experiments(variant, world):
    if variant not in (*PARENT, *CONTROLS) or world not in ("wind", "v1compat"):
        raise ValueError("unknown evaluation cell")
    trials = {"main": tuple(registration()["scenarios"]), "speed_clamp": ("normal",)}
    if world == "wind" and variant in ("VO3", "GRU2"):
        trials.update({k: ("occlusion",) for k in E1})
    return trials


def files(folder, card):
    return dict(
        model_card=file_sha256(folder / "model_card.json"),
        vectors=card["vectors"],
        checkpoint=card["checkpoint"],
    )


def validate_card(card, parent, seed, main):
    cfg = registration()
    i = card["identity"]
    check_training_endpoint(card)
    if (
        i["seed"] != seed
        or i["variant"] != parent
        or parent not in PRIMARY + STRUCTURAL
        or i["config"].get("wave2", {}).get("arm") != "conflict"
        or card["step"] != 306
        or card["env_steps"] != cfg["training"]["steps"]
        or any(card[k] != cfg["training"][k] for k in ("critic_steps", "actor_steps"))
        or (parent == "VO2") != (main is None)
        or i.get("matched_main") != main
        or i["world_version"] != cfg["world_version"]
        or i["frozen_version"] != cfg["frozen_version"]
        or (
            parent == "VO2"
            and seed == cfg["pilot"]
            and (
                card["checkpoint"] != cfg["pilot_checkpoint"]
                or card["dynamics"] != cfg["pilot_dynamics"]
            )
        )
    ):
        raise ValueError("invalid final actor, reference, recipe or budget")


def certify(folder, models, parent, seed, destination, main=None):
    """Require the original checkpoint, including optimizer history and 64 s evidence."""
    reference = None
    if parent != "VO2":
        if main is None:
            raise ValueError("missing verified main")
        primary = read(main / "model_card.json")
        validate_card(primary, "VO2", seed, None)
        reference = files(main, primary)
        receipt = read(main / "proof.json")
        if receipt["files"] != reference or receipt["seed"] != seed or receipt["spec"] != SPEC_HASH:
            raise ValueError("incorrect paired main")
    elif main is not None:
        raise ValueError("the primary actor must be independent")
    card = audit_ppo(folder, models, parent, seed, 306)
    validate_card(card, parent, seed, reference)
    keys = files(folder, card)
    destination.mkdir(parents=True, exist_ok=True)
    for name, key in (("vectors.pt", "vectors"), ("model_card.json", "model_card")):
        path = destination / name
        if not path.exists():
            write_file(path, lambda f, name=name: f.write((folder / name).read_bytes()))
        if file_sha256(path) != keys[key]:
            raise ValueError("different model already in the destination")
    evidence = dict(seed=seed, parent=parent, spec=SPEC_HASH, files=keys, main=reference)
    proof = destination / "proof.json"
    if not proof.exists():
        write_new(proof, evidence)
    if read(proof) != evidence:
        raise ValueError("different certification")
    return file_sha256(proof)


def certified_actor(models, actors, variant, seed, proofs, device):
    parent = PARENT[variant]
    key = f"{parent}-{seed}"
    folder = actors / key
    if file_sha256(folder / "proof.json") != proofs[key]:
        raise ValueError("actor not present in this sealed run")
    main = None
    if parent != "VO2":
        main_key = f"VO2-{seed}"
        main_path = actors / main_key / "proof.json"
        if file_sha256(main_path) != proofs[main_key]:
            raise ValueError("unverified paired reference")
        reference = read(main_path)
        if (reference["seed"], reference["parent"], reference["spec"], reference["main"]) != (
            seed,
            "VO2",
            SPEC_HASH,
            None,
        ):
            raise ValueError("different seed, protocol or graph")
        main = reference["files"]
    circuit = load_circuit(
        models, REGISTRY, parent, seed, device, structural_control=parent in STRUCTURAL
    )
    card = restore_vectors(circuit, folder)
    validate_card(card, parent, seed, main)
    if (
        read(folder / "proof.json")
        != dict(seed=seed, parent=parent, spec=SPEC_HASH, files=files(folder, card), main=main)
        or circuit.initial_dynamics != card["identity"]["kl_reference"]["dynamics"]
        or frozen_fingerprint(circuit.policy) != circuit.initial_frozen
    ):
        raise ValueError("endpoint, paired training source or frozen weights differ")
    return CircuitActor(circuit), card["dynamics"]


def historical(models, variant, seed, device):
    if variant == "GRU2":
        policies, sources = load_pair(models, seed, device)
        return V2Actor(policies[variant]), sources[variant]
    if variant == "VO2":
        circuit = load_circuit(models, REGISTRY, variant, seed, device)
        return CircuitActor(circuit), circuit.initial_dynamics
    if variant != "VO-late" or file_sha256(V1) != V1_HASH:
        raise ValueError("unknown historical comparator")
    _, protocol = settings()
    v1_seed = int(protocol["v1_reference_seeds"][seed])
    folder = models / "VO-late" / f"seed_{v1_seed}" / "actor"
    inventory = read(V1)[str(v1_seed)]
    if any(file_sha256(folder / k) != digest for k, digest in inventory.items()):
        raise ValueError("unknown v1 input")
    policy, card, digest = load_v1_artifact(folder, protocol)
    if card["v2_train_seed"] != seed or digest != inventory["weights.pt"]:
        raise ValueError("wrong v1 pairing")
    return V1Actor(policy.to(device).eval().requires_grad_(False)), digest


class Observer:
    """The recorder uses only commands and world outcomes; retain no neural trace."""

    def __init__(self, actor):
        self.actor = actor

    def reset(self, batch, device):
        self.features = torch.empty((batch, 0), device=device)
        self.actor.reset(batch, device)

    def act(self, obs, reset_mask):
        return self.actor.act(obs, reset_mask)


def intervention(actor, trial, contract):
    if trial in ("main", "occlusion_baseline"):
        return actor
    if trial == "speed_clamp":
        return SpeedClamp(actor, 0.20)
    if trial not in ("swap_odor", "rotate_wind"):
        raise ValueError("unregistered intervention")
    transform = swap_odor if trial == "swap_odor" else rotate_wind(90.0, contract.antenna_angle_deg)
    return ObservationAblation(actor, transform, window=(8.0, 38.0), control_dt=0.05)


def augment(records, result, data, trial):
    # All information from the observer is used here, after the episode has ended.
    for j, r in enumerate(records):
        r["trial"] = trial
        outcome, count = range_outcome(r)
        r["outcome"] = r["contact"] if outcome == "contact" else outcome
        r["far_steps"] = count[0] if count is not None else None
        r["angular_miss_steps"] = count[1] if count is not None else None
        r["speed_distance"] = jsonable({k: v[j] for k, v in result.speed_distance.items()})
        if r["scenario"] != "occlusion":
            continue
        r["snapshot_xy"] = result.snapshot_xy[j] if r["steps"] > 160 else None
        r.update(jsonable({k: v[j] for k, v in result.occlusion_phases.items()}))
        segment = slice(160, min(760, r["steps"]))
        d = data["d"][j, segment].numpy()
        bearing = data["bearing"][j, segment].numpy()
        measure = drift(bearing, d)
        if measure["deviation"] is not None:
            begin = measure["deviation"]
            inside = np.abs(bearing[begin : begin + 80]) <= np.pi / 4
            back = next((i for i in range(len(inside) - 4) if inside[i : i + 5].all()), None)
            measure["back_before_far4"] = (
                None
                if measure["recovered4"] is None
                else back is not None and (measure["far"] is None or begin + back < measure["far"])
            )
        r["yaw"] = measure
        r["occluded_steps"] = len(d)
        for label, mask in (
            ("occluded", d >= 0),
            ("close", d <= 1.0),
            ("distant", d >= 2.0),
            ("aligned_distant", (d >= 2.0) & (np.abs(bearing) <= np.pi / 4)),
        ):
            speed = data["command"][j, segment, 0].numpy()[mask]
            r[label + "_speed"] = {"n": len(speed), "total": float(speed.sum(dtype=np.float64))}


@torch.no_grad()
def collect(actor, digest, variant, seed, world, motion, trial, revision, device, *, smoke=False):
    cfg, _ = settings()
    cases = experiments(variant, world)[trial]
    if smoke:
        # The visual frontend stacks two eyes per animal. CPU CSR supports two columns.
        cases = ("occlusion",) if trial == "main" else cases
    if (
        motion not in cfg["motions"]
        or not re.fullmatch("[0-9a-f]{40}", revision)
        or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        raise ValueError("invalid cell identity")
    if not smoke and device != "cuda":
        raise ValueError("formal cells require the paired CUDA family")
    numbers = [91001] if smoke else episode_seeds(seed)
    labels = [
        dict(scenario=name, noise_scale=cfg["noise_scale"] if name == "noise" else None)
        for name in cases
        for _ in numbers
    ]
    seeds = numbers * len(cases)
    contract = SensorContractV2.from_json(ROOT / "configs/v2/sensor_contract.json")
    sim = simulation(contract, world, motion, [k["scenario"] for k in labels], device)
    policy = Observer(intervention(actor, trial, contract))
    recorder = Recorder(sim, policy)
    mode = MatchedInference() if device == "cuda" else nullcontext()
    with mode:
        result = run_episodes(recorder, policy, seeds, 1200, snapshot_step=160)
    if device == "cuda" and isinstance(actor, CircuitActor) and not mode.calls:
        raise ValueError("fixed-order inference not used")
    records = to_records(
        result,
        labels,
        run_id="smoke" if smoke else MATRIX,
        variant=variant,
        train_seed=seed,
        world=world,
        motion=motion,
        artifact_sha256=digest,
        commit=revision,
    )
    data = recorder.finish(records)
    if [r["episode_seed"] for r in records] != seeds:
        raise ValueError("changed episode order")
    augment(records, result, data, trial)
    if isinstance(actor, CircuitActor):
        p = actor.circuit.policy
        if (
            fingerprint(changes(p)) != digest
            or frozen_fingerprint(p) != actor.circuit.initial_frozen
        ):
            raise ValueError("evaluation modified the policy")
    return records


def evaluate(args):
    torch.set_num_threads(1)
    disable_tf32()
    if args.seed not in registration()["train_seeds"]:
        raise ValueError("unknown seed")
    if args.variant in PARENT:
        f = args.actors / "proofs.json"
        if file_sha256(f) != args.proofs:
            raise ValueError("unknown actor inventory")
        actor, digest = certified_actor(
            args.models, args.actors, args.variant, args.seed, read(f), args.device
        )
    else:
        actor, digest = historical(args.models, args.variant, args.seed, args.device)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    cfg = registration()
    cells = {}
    for world in cfg["worlds"]:
        for motion in cfg["motions"]:
            for trial in experiments(args.variant, world):
                started = time.monotonic()
                name = f"{world}-{motion}-{trial}"
                rows = collect(
                    actor,
                    digest,
                    args.variant,
                    args.seed,
                    world,
                    motion,
                    trial,
                    args.revision,
                    args.device,
                )
                raw = "".join(json_line(r) for r in rows).encode()
                sha = write_file(dest / (name + ".jsonl"), lambda f, raw=raw: f.write(raw))
                cells[name] = dict(
                    sha256=sha, summary=summary(rows), seconds=time.monotonic() - started
                )
                print(
                    "CELL",
                    args.variant,
                    args.seed,
                    name,
                    len(rows),
                    round(cells[name]["seconds"], 2),
                    flush=True,
                )
    write_new(
        dest / "matrix.json",
        dict(
            version=MATRIX,
            spec=SPEC_HASH,
            revision=args.revision,
            seed=args.seed,
            variant=args.variant,
            dynamics=digest,
            cells=cells,
            proofs=args.proofs,
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
        ),
    )


def main():
    p = argparse.ArgumentParser()
    for key in ("models", "actors", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--variant", choices=(*PARENT, *CONTROLS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--proofs", required=True)
    p.set_defaults(device="cuda")
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
