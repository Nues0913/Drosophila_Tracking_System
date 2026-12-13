"""Matched research-only closed loops with a locked pre-declared extra group."""

import argparse
import time
from pathlib import Path

import torch
from flytrack_v3.circuit import CircuitActor, check_anatomy, load_circuit

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_exchange import closed_loop, identity
from scripts.v3.circuit_factor import CONDITIONS, apply_arm, checkpoint, load_study
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_ppo import (
    ALGORITHM,
    SPEED_GROUP,
    SPEED_STUDY,
    parameters,
    verify_checkpoint,
)
from scripts.v3.circuit_world import evaluate, settings


def matched_pair(card, control):
    """Accept only the declared endpoint and its exact fixed-readout control."""
    info, fixed = card["identity"], control["identity"]
    if (
        control["vectors"] != info["control"]
        or control["checkpoint"] != info["control_checkpoint"]
        or fixed["data"] != info["data"]
        or control["step"] != card["step"]
        or not control["audit"]["neutral"]["eligible"]
        or control["replay"]["restoration_error"] != 0
    ):
        raise ValueError("unmatched comparison")
    if "algorithm" not in info:
        if "algorithm" in fixed or card["step"] != 96 or not card["sampler_matched"]:
            raise ValueError("unmatched fourth-round training")
        return
    if (
        info["algorithm"] != SPEED_STUDY
        or info["extra"] != SPEED_GROUP
        or fixed["algorithm"] != ALGORITHM
        or fixed["revision"] != info["control_revision"]
        or any(
            info[k] != v for k, v in fixed.items() if k not in ("revision", "algorithm", "study")
        )
        or info["config"] != parameters(256, 306)
        or info["kl_reference"] != {"mode": "vo2", "dynamics": info["initial"]}
        or card["step"] != info["config"]["updates"]
        or card["factor_replay"]["restoration_error"] != 0
        or any(
            row["env_steps"] != info["config"]["total_env_steps"]
            or row["actor_steps"] <= 0
            or not row["privilege_check"]["privileged_removed"]
            or row["privilege_check"]["action_error"] != 0
            or row["stage1_replay"]["restoration_error"] != 0
            for row in (control, card)
        )
    ):
        raise ValueError("unmatched recurrent PPO experiment")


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
    matched_pair(card, control)
    if args.development and info.get("algorithm") != SPEED_STUDY:
        raise ValueError("only the matched PPO speed endpoint has a development grid")
    if info.get("algorithm") == SPEED_STUDY:
        for path, record in ((args.study, card), (args.control, control)):
            verify_checkpoint(checkpoint(path, record), record, record["identity"])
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

    if args.development:
        try:
            return evaluate(
                CircuitActor(circuits["joint"]),
                args.out,
                args.world,
                args.motion,
                settings()[0]["scenarios"],
                64,
                1000,
                args.revision,
                speed_study=card,
            )
        finally:
            for c in circuits.values():
                restore(c)

    return closed_loop(
        args,
        circuits,
        32,
        1,
        17000,
        start,
        restore,
        card["vectors"],
        dict(
            extra=name,
            control=control["vectors"],
            algorithm=info.get("algorithm"),
            parent_restored=True,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "out", "study", "control"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--world", choices=settings()[0]["worlds"], required=True)
    parser.add_argument("--motion", choices=settings()[0]["motions"], required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--development", action="store_true", help="paired joint PPO endpoint only")
    run(parser.parse_args())
