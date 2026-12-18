"""E2 evaluation. Only the registered final selection, and the two unmodified controls."""

import argparse
from pathlib import Path

import torch
from flytrack_v3.circuit import load_circuit
from flytrack_v3.response_search import STEPS

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.direct_eval import PANELS as EARLIER
from scripts.v3.direct_eval import endpoint as previous_control
from scripts.v3.direct_train import precision
from scripts.v3.response_train import Policies, verified
from scripts.v3.step2_eval import measure
from scripts.v3.step2_report import require

HOLDOUT = 93700
PANELS = {**EARLIER, HOLDOUT: EARLIER[1000]}
MODELS = ("vo2", "conflict", "response")


def endpoint(c, inputs, revision, arm, weights):
    require(arm in MODELS and (arm == "response") == (weights is not None), "unregistered endpoint")
    if arm == "response":
        p = Policies(c, inputs, revision)
        return verified(c, p, weights, STEPS)[-1]
    return previous_control(c, inputs, revision, arm, weights)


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
