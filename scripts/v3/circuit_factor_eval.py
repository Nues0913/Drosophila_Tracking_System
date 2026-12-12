"""Matched research-only closed loops with a locked pre-declared extra group."""

import argparse
import time
from pathlib import Path

import torch
from flytrack_v3.circuit import check_anatomy, load_circuit

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_exchange import closed_loop, identity
from scripts.v3.circuit_factor import CONDITIONS, apply_arm, load_study
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_world import settings


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    if len(args.revision) != 40 or set(args.revision) - set("0123456789abcdef"):
        raise ValueError("unknown research source")
    keys = (*CONDITIONS, "control")
    circuits = {k: load_circuit(args.models, REGISTRY, "VO2", 1, "cuda") for k in keys}
    initial = identity(circuits["parent"].policy)
    if any(identity(c.policy) != initial for c in circuits.values()):
        raise ValueError("different parent policies")
    card, original, updated = load_study(circuits["joint"], args.study)
    control = restore_vectors(circuits["control"], args.control)
    info = card["identity"]
    name = info["extra"]
    if (
        card["step"] != 96
        or not card["sampler_matched"]
        or control["vectors"] != info["control"]
        or control["checkpoint"] != info["control_checkpoint"]
        or control["identity"]["data"] != info["data"]
    ):
        raise ValueError("unmatched comparison")
    for key in CONDITIONS:
        p = circuits[key].policy
        apply_arm(p, name, original, updated, key)
        check_anatomy(p)
    signatures = {k: identity(c.policy) for k, c in circuits.items()}
    if (
        signatures["parent"] != initial
        or signatures["parent"]["core"] != signatures["extra"]["core"]
        or signatures["three"]["core"] != signatures["joint"]["core"]
        or signatures["parent"]["frozen"] != signatures["three"]["frozen"]
        or signatures["extra"]["frozen"] != signatures["joint"]["frozen"]
        or len({x["artifact"] for x in signatures.values()}) != len(keys)
    ):
        raise ValueError("incomplete or aliased experiment")

    def restore(c):
        apply_arm(c.policy, name, original, updated, "parent")
        if identity(c.policy) != initial:
            raise ValueError("parent not restored")

    return closed_loop(
        args,
        circuits,
        32,
        1,
        17000,
        start,
        restore,
        card["vectors"],
        dict(extra=name, control=control["vectors"], parent_restored=True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "out", "study", "control"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--world", choices=settings()[0]["worlds"], required=True)
    parser.add_argument("--motion", choices=settings()[0]["motions"], required=True)
    parser.add_argument("--revision", required=True)
    run(parser.parse_args())
