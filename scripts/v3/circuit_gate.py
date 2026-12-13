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
from flytrack_v3.circuit import STRUCTURAL, load_circuit
from flytrack_v3.plasticity import Fit

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_compare import CONDITIONS, compare
from scripts.v3.circuit_factor import checkpoint
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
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
    if len(cards) != 4 or len(collections) != 8:
        raise ValueError("need four students and eight collections")
    cfg, _ = settings()
    seed = circuit.policy.config.init_seed
    common = dict(
        protocol=file_sha256(DEV),
        variant=circuit.policy.variant,
        parent=circuit.parent_digest,
        seed=seed,
        frozen=cards[-1]["identity"]["frozen"],
        chunk=80,
    )
    previous = circuit.initial_dynamics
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
        expected = dict(
            **common,
            study="circuit-development",
            original=previous,
            reference=circuit.initial_dynamics,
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
        if not steps or any(step != card["step"] for step in steps):
            raise ValueError("Stage 1 optimizer steps disagree")
        cards.append(card)
    proof = check_rounds(circuit, cards, [collection_manifest(f) for f in archives])
    proof["cards"] = [file_sha256(f / "model_card.json") for f in folders]
    proof["archives"] = [file_sha256(f) for f in archives]
    return proof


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
        parent not in ("VO2", *STRUCTURAL)
        or circuit.structural_control != (parent in STRUCTURAL)
        or identity["variant"] != parent
        or identity.get("algorithm")
        or first["variant"] != parent
        or first["parent_variant"] != parent
        or final["parent_variant"] != parent
        or final["variant"] != parent[:-1] + "3"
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
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--parent", choices=("VO2", *STRUCTURAL), default="VO2")
    parser.add_argument("--prior-rounds", type=Path, nargs=3, help="first three Stage 1 endpoints")
    parser.add_argument("--collections", type=Path, nargs=8, help="wind, Puff pairs in round order")
    args = parser.parse_args()
    if bool(args.prior_rounds) != bool(args.collections):
        parser.error("provide both prior rounds and collection archives")
    circuit = load_circuit(
        args.models, REGISTRY, args.parent, args.seed, structural_control=args.parent in STRUCTURAL
    )
    card = restore_vectors(circuit, args.vectors)
    record = qualification(circuit, card, args.baseline, args.candidate)
    if args.prior_rounds:
        record["training"] = training_history(
            circuit, [*args.prior_rounds, args.vectors], args.collections
        )
        if record["training"]["rounds"][-1]["dynamics"] != record["dynamics"]:
            raise ValueError("retention and training endpoints disagree")
    print("STAGE1", write_new(args.out, record), record["gate"])
