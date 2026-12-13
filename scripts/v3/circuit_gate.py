"""Stage 1 retention check against the unmodified member of each graph family.

Read the original paired episode files, never a hand-entered success table.
This test is not a selection rule for the final, held-out experiments.
"""

import argparse
from pathlib import Path

from flytrack_v3.circuit import STRUCTURAL, load_circuit

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_compare import CONDITIONS, compare
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new

WORLDS = {"v1compat", "wind"}
MOTIONS = {"curved", "wander"}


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
    args = parser.parse_args()
    circuit = load_circuit(
        args.models, REGISTRY, args.parent, args.seed, structural_control=args.parent in STRUCTURAL
    )
    card = restore_vectors(circuit, args.vectors)
    record = qualification(circuit, card, args.baseline, args.candidate)
    print("STAGE1", write_new(args.out, record), record["gate"])
