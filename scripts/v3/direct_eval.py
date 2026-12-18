"""Run the ordinary, independent V3 evaluator on the locked E1 endpoints."""

import argparse
from pathlib import Path

import torch
from flytrack_v3.circuit import load_circuit
from flytrack_v3.direct_search import STEPS
from flytrack_v3.ppo_wave import HOLDOUT as EARLY

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.direct_train import Basis, precision, verified
from scripts.v3.recovery_eval import CONFLICT_REVISION, restore
from scripts.v3.recovery_eval import PANELS as OLD
from scripts.v3.step2_eval import measure
from scripts.v3.step2_report import require

HOLDOUT = 92400
PANELS = {**OLD, EARLY: OLD[1000], HOLDOUT: OLD[1000]}
MODELS = ("vo2", "conflict", "direct")


def endpoint(c, inputs, revision, arm, weights):
    require(arm in MODELS and (arm == "direct") == (weights is not None), "unregistered endpoint")
    if arm == "direct":
        basis = Basis(c, inputs, revision)
        return verified(c, basis, weights, STEPS)[-1]
    if arm == "conflict":
        return restore(c, arm, inputs / "conflict", CONFLICT_REVISION)
    return None


@torch.no_grad()
def run(models, inputs, arm, revision, out, weights=None):
    precision()
    c = load_circuit(models, REGISTRY, "VO2", 1, "cuda")
    card = endpoint(c, inputs, revision, arm, weights)
    if arm == "conflict":
        weights = inputs / "conflict"
    return measure(c, card, arm, weights, out, revision, PANELS, performance_only=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("models", "inputs", "out", "weights"):
        cli.add_argument("--" + k, type=Path, required=k != "weights")
    cli.add_argument("--revision", required=True)
    cli.add_argument("--arm", choices=MODELS, required=True)
    print("EVALUATED", run(**vars(cli.parse_args())), flush=True)
