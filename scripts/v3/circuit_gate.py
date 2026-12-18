"""Stage 1 retention check against the unmodified member of each graph family.

Read the original paired episode files, never a hand-entered success table.
This test is not a selection rule for the final, held-out experiments.
"""

import argparse
import hashlib
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

from flytrack_core.contracts import file_sha256
from flytrack_v3.chemistry import DETECT, WINDOW
from flytrack_v3.circuit import FROZEN_VERSION, STRUCTURAL, load_circuit
from flytrack_v3.control_modalities import MODALITIES, restrictions
from flytrack_v3.plasticity import Fit
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_compare import CONDITIONS, compare, compatible_pair
from scripts.v3.circuit_factor import checkpoint
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_windows import window_plan
from scripts.v3.circuit_world import DEV, episode_numbers, settings

WORLDS = {"v1compat", "wind"}
MOTIONS = {"curved", "wander"}
SCHEDULE = ((0.00045, 1.0), (0.00032, 0.5), (0.00021, 0.25), (0.00010, 0.0))


def collection_manifest(archive):
    """Hash the actual training tensors in place, without extracting an archive."""
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        manifests = [n for n in names if n.endswith("/manifest.json")]
        if len(manifests) != 1 or len(names) != len(set(names)):
            raise ValueError("require one unambiguous collection archive")
        meta = json.loads(z.read(manifests[0]))
        member = manifests[0].removesuffix("manifest.json") + "data.pt"
        with z.open(member) as data:
            if hashlib.file_digest(data, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError("collection tensor digest mismatch")
    return meta


def check_rounds(circuit, cards, collections):
    """Check the registered four-round training budget independently of retention."""
    return _check_schedule(
        cards,
        collections,
        seed=circuit.policy.config.init_seed,
        variant=circuit.policy.variant,
        parent=circuit.parent_digest,
        frozen=circuit.initial_frozen,
        initial=circuit.initial_dynamics,
    )


def _check_schedule(cards, collections, *, seed, variant, parent, frozen, initial):
    if len(cards) != 4 or len(collections) != 8:
        raise ValueError("need four students and eight collections")
    cfg, _ = settings()
    if type(seed) is not int or seed not in cfg["train_seeds"]:
        raise ValueError("unexpected training seed")
    common = dict(
        protocol=file_sha256(DEV),
        variant=variant,
        **restrictions(variant),
        parent=parent,
        seed=seed,
        frozen=frozen,
        chunk=80,
        world_version=WORLD_VERSION,
        frozen_version=FROZEN_VERSION,
    )
    previous = initial
    warm = None
    data, samples, result = [], 0, []
    for i, (lr, demo) in enumerate(SCHEDULE):
        card = cards[i]
        identity = card["identity"]
        offset = 11000 + i * 1000
        pair = collections[2 * i : 2 * i + 2]
        for world, m in zip(("wind", "v1compat"), pair, strict=True):
            expected = dict(
                **common,
                split="collect",
                collection="observation-dagger-v1",
                detect=DETECT,
                pair_window=WINDOW,
                source=previous,
                world=world,
                counts=[32, 20, 16, 12],
                steps=1200,
                offset=offset,
                episodes=episode_numbers(cfg, "collect", seed, offset, 80),
                demo=demo,
            )
            if (
                any(m.get(k) != v for k, v in expected.items())
                or m["sha256"] in data
                or len(m["motion_wander"]) != 80
                or m["motion_wander"] != pair[0]["motion_wander"]
                or not 80 <= m["samples"] <= 96000
                or sum(m["case_counts"]) != m["samples"]
                or not 0 <= m["teacher_actions"] <= m["samples"]
                or (demo in (0, 1) and m["teacher_actions"] != demo * m["samples"])
            ):
                raise ValueError(f"round {i + 1} {world} observation collection mismatch")
            samples += m["samples"]
            data.append(m["sha256"])
        fit = Fit(
            seed=6200 + seed,
            lr=lr,
            chemical_factor=1,
            pair_weight=1,
            turn_scale="initial",
            visible_huber=1,
            visible_kl=128,
        )
        windows = window_plan(collections[: 2 * (i + 1)], fit.seed)[-1]
        expected = dict(
            **common,
            windows=windows,
            study="circuit-development",
            original=previous,
            reference=initial,
            warm_start=warm,
            data=data,
            samples=samples,
            fit=asdict(fit),
            refresh_every=48,
        )
        if (
            any(identity.get(k) != v for k, v in expected.items())
            or card["step"] != 96
            or card["dynamics"] == previous
            or "algorithm" in identity
        ):
            raise ValueError(f"round {i + 1} student or cumulative training budget mismatch")
        previous, warm = card["dynamics"], card["vectors"]
        result.append(
            dict(
                round=i + 1,
                optimizer_steps=card["step"],
                window_sha256=windows["sha256"],
                offset=offset,
                demo=demo,
                lr=lr,
                samples=[m["samples"] for m in pair],
                teacher_actions=[m["teacher_actions"] for m in pair],
                data=data[-2:],
                checkpoint=card["checkpoint"],
                vectors=warm,
                dynamics=previous,
            )
        )
    return dict(**common, updates=4 * 96, samples=samples, rounds=result)


def training_history(circuit, folders, archives):
    cards = []
    for folder in folders:
        card = restore_vectors(circuit, folder)
        state = checkpoint(folder, card)
        steps = [int(v["step"]) for v in state["optimizer"]["state"].values()]
        param_ids = [p for g in state["optimizer"]["param_groups"] for p in g["params"]]
        if (
            len(param_ids) != 3
            or len(set(param_ids)) != 3
            or set(param_ids) != set(state["optimizer"]["state"])
            or any(step != card["step"] for step in steps)
        ):
            raise ValueError("Stage 1 optimizer steps disagree")
        cards.append(card)
    manifests = [collection_manifest(f) for f in archives]
    proof = check_rounds(circuit, cards, manifests)
    proof.update(students=cards, collections=manifests)
    proof["cards"] = [file_sha256(f / "model_card.json") for f in folders]
    proof["archives"] = [file_sha256(f) for f in archives]
    return proof


def verify_qualification(identity):
    """Recheck an embedded Stage 1 receipt, including the four source cards.

    The PPO checkpoint binds this exact receipt. The individual archives and
    optimiser files are hashed and opened by training_history before PPO.
    """
    receipt = identity.get("retention") or {}
    proof = receipt.get("training") or {}
    cards = proof.get("students", [])
    collections = proof.get("collections", [])
    if len(cards) != 4 or len(collections) != 8:
        raise ValueError("missing four-round Stage 1 proof")
    hashes = [
        hashlib.sha256(
            (json.dumps(c, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        ).hexdigest()
        for c in cards
    ]
    archives = proof.get("archives", [])
    if (
        proof.get("cards") != hashes
        or len(archives) != 8
        or len(set(archives)) != 8
        or not all(len(x) == 64 and not set(x) - set("0123456789abcdef") for x in archives)
        or not receipt.get("gate", {}).get("eligible")
        or identity.get("stage1") != hashes[-1]
        or identity.get("warm_start") != cards[-1]["vectors"]
        or identity.get("original") != cards[-1]["dynamics"]
        or identity.get("world_version") != WORLD_VERSION
        or identity.get("frozen_version") != FROZEN_VERSION
    ):
        raise ValueError("unbound or ineligible Stage 1 evidence")
    expected = _check_schedule(
        cards,
        collections,
        seed=identity["seed"],
        variant=identity["variant"],
        parent=identity["parent"],
        frozen=identity["frozen"],
        initial=cards[0]["identity"]["original"],
    )
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError("Stage 1 budget mismatch")
    evidence = receipt.get("evidence", {})
    if (
        evidence.get("before", {}).get("dynamics") != cards[0]["identity"]["original"]
        or evidence.get("after", {}).get("dynamics") != identity["original"]
        or evidence["after"].get("vectors") != identity["warm_start"]
        or receipt["gate"] != retention(evidence)
    ):
        raise ValueError("unverified Stage 1 retention evidence")
    for entry in (evidence["before"], evidence["after"]):
        if (
            any(
                entry.get(k) != identity[k]
                for k in ("world_version", "frozen_version", "parent", "seed", "frozen")
            )
            or entry.get("parent_variant") != identity["variant"]
            or (entry.get("n"), entry.get("offset")) != (64, 1000)
        ):
            raise ValueError("Stage 1 comparison does not match the PPO parent")
    if (
        evidence["before"]["variant"] != identity["variant"]
        or evidence["after"]["variant"] != identity["variant"] + "-development"
        or not compatible_pair(evidence["before"], evidence["after"])
    ):
        raise ValueError("mismatched Stage 1 evaluation conditions")


def qualified_start(circuit, card, baseline, candidate, folders, archives):
    """Keep retention diagnostics separate from permission to start PPO."""
    if not folders or not archives:
        raise ValueError("Stage 1 requires all prior rounds and collection archives")
    record = qualification(circuit, card, baseline, candidate)
    training = training_history(circuit, folders, archives)
    if (
        training["rounds"][-1]["dynamics"] != record["dynamics"]
        or training["rounds"][-1]["vectors"] != record["vectors"]
        or training["students"][-1] != card
    ):
        raise ValueError("retention and training endpoints disagree")
    record["training"] = training
    return record


def retention(report):
    if set(report["worlds"]) != WORLDS or report["split"] != "development":
        raise ValueError("require two complete development worlds")
    checks, drops = {}, {}
    extra, episodes = 0, 0
    for world, cells in report["worlds"].items():
        if set(cells["motions"]) != MOTIONS:
            raise ValueError("need paired motions")
        for name in CONDITIONS:
            ref = cells["before"][name]
            test = cells["after"][name]
            if ref["n"] != 128 or test["n"] != ref["n"]:
                raise ValueError("need 64 episodes per motion and scenario")
            if name in ("normal", "noise"):
                loss = ref["success"] - test["success"]
                key = world + "/" + name
                drops[key] = 100 * loss / ref["n"]
                checks[key] = 100 * loss <= 2 * ref["n"]
            if name != "occlusion":
                extra += test["collision"] - ref["collision"]
                episodes += ref["n"]
    checks["pooled_contacts"] = 100 * extra <= 2 * episodes
    return dict(
        success_drop_pp=drops,
        non_occluded_episodes=episodes,
        contact_increase=extra,
        contact_increase_pp=100 * extra / episodes,
        checks=checks,
        eligible=all(checks.values()),
    )


def qualification(circuit, card, baseline, candidate):
    report = compare(baseline, candidate)
    parent = circuit.policy.variant
    identity = card["identity"]
    first = report["before"]
    final = report["after"]
    neutral = card["audit"]["neutral"]
    probe = card["replay"]
    if (
        parent not in ("VO2", *STRUCTURAL, *MODALITIES)
        or circuit.structural_control != (parent in STRUCTURAL)
        or identity["variant"] != parent
        or identity.get("modality_control") != restrictions(parent).get("modality_control")
        or identity.get("algorithm")
        or first["variant"] != parent
        or first["parent_variant"] != parent
        or final["parent_variant"] != parent
        or final["variant"] != parent + "-development"
        or final.get("vectors") != card["vectors"]
        or card.get("step") != 96
        or identity.get("world_version") != WORLD_VERSION
        or identity.get("frozen_version") != FROZEN_VERSION
        or any(item.get("frozen") != identity["frozen"] for item in (first, final))
        or (first["n"], first["offset"]) != (64, 1000)
        or first["seed"] != identity["seed"]
        or first["parent"] != circuit.parent_digest
        or first["dynamics"] != circuit.initial_dynamics
        or final["dynamics"] != card["dynamics"]
        or final["dynamics"] == first["dynamics"]
        or neutral["frozen"] != identity["frozen"]
        or neutral["dynamics"] != card["dynamics"]
        or not neutral["eligible"]
        or not neutral["finite_64s"]
        or neutral["neutral"][-1]["end_s"] != 64
        or not card["audit"]["signed_graph_unchanged"]
        or probe["restoration_error"] != 0
        or set(probe["strata"]) != {"occluded", "visible"}
    ):
        raise ValueError("mismatched model or missing Stage 1 circuit evidence")
    for row in probe["strata"].values():
        if (
            row["restoration_error"] != 0
            or row["after"] != row["rescued"]
            or row["before"]["steps"] != row["after"]["steps"]
            or row["after"]["steps"] <= 0
            or row["after"]["sequences"] <= 0
        ):
            raise ValueError("invalid stratified core rollback")
    return dict(
        study="stage1-development-retention",
        vectors=card["vectors"],
        dynamics=card["dynamics"],
        gate=retention(report),
        evidence=report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate"):
        parser.add_argument("--" + name, type=Path, nargs="+", required=True)
    for name in ("models", "vectors", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--parent", choices=("VO2", *STRUCTURAL, *MODALITIES), default="VO2")
    parser.add_argument(
        "--prior-rounds", type=Path, nargs=3, required=True, help="first three Stage 1 endpoints"
    )
    parser.add_argument(
        "--collections", type=Path, nargs=8, required=True, help="wind, Puff pairs in round order"
    )
    args = parser.parse_args()
    circuit = load_circuit(
        args.models, REGISTRY, args.parent, args.seed, structural_control=args.parent in STRUCTURAL
    )
    card = restore_vectors(circuit, args.vectors)
    record = qualified_start(
        circuit,
        card,
        args.baseline,
        args.candidate,
        [*args.prior_rounds, args.vectors],
        args.collections,
    )
    print("STAGE1", write_new(args.out, record), record["gate"])
