"""Wave 2 evaluation. Validate the archived A-3 checkpoint or a new complete endpoint."""

import argparse
import os
from pathlib import Path

import torch
from flytrack_v3 import ppo_wave2 as wave
from flytrack_v3.circuit import load_circuit
from flytrack_v3.deterministic import disable_tf32

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_factor import checkpoint
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_ppo import parameters, verify_checkpoint
from scripts.v3.step2_eval import PANELS as PREVIOUS
from scripts.v3.step2_eval import check_arm as check_step2
from scripts.v3.step2_eval import measure
from scripts.v3.wave2_bias import load_bias

PANELS = {**PREVIOUS, wave.HOLDOUT: PREVIOUS[1000]}
MODELS = ("vo2", "a3", *wave.ARMS)
PARENT_REVISION = "6bf0000c37b42c47bd69cfad99be8534ae94836b"
A3 = "893dc2f5de92aaa05b9e9ad80c235dd43c6a1d36bcad76667c7235da6a334b0f"


def check_arm(card, arm, revision):
    if arm == "vo2" and card is None:
        return
    if card is None or arm not in MODELS[1:]:
        raise ValueError("unregistered endpoint")
    meta = card["identity"]
    if arm == "a3":
        check_step2(card, arm, PARENT_REVISION)
        if card["checkpoint"] != A3:
            raise ValueError("different Step 2 reference")
    else:
        cfg = wave.configure(parameters(256, 306), arm)
        if (
            meta["algorithm"] != wave.ALGORITHM
            or meta["revision"] != revision
            or meta["config"] != cfg
            or card["step"] != cfg["updates"]
        ):
            raise ValueError("mismatched Wave 2 recipe or budget")
    if (
        meta["seed"] != 1
        or meta["variant"] != "VO2"
        or meta["original"] != wave.DYNAMICS
        or meta["kl_reference"]["mode"] != "vo2"
        or meta["collection_seed"] != 1240100000
        or card["env_steps"] != 10_027_008
        or card["actor_steps"] < 1
        or not card["audit"]["neutral"]["eligible"]
        or not card["audit"]["signed_graph_unchanged"]
        or not card["audit"]["neutral"]["finite_64s"]
        or (arm != "bias" and card["audit"]["neutral"]["dynamics"] != card["dynamics"])
        or (
            arm == "bias"
            and (
                card["audit"]["frozen_after_factor_removal"] != meta["frozen"]
                or card["audit"]["neutral"]["frozen"] != card["audit"]["actual_nonvector_hash"]
                or card["audit"]["actual_nonvector_hash"] == meta["frozen"]
                or card["factor_replay"]["restoration_error"] != 0
            )
        )
        or not card["privilege_check"]["privileged_removed"]
        or card["privilege_check"]["action_error"] != 0
        or card["replay"]["restoration_error"] != 0
        or card["stage1_replay"]["restoration_error"] != 0
    ):
        raise ValueError("unqualified Wave 2 endpoint")


@torch.no_grad()
def perform(models, arm, weights, out, revision):
    torch.set_num_threads(1)
    disable_tf32()
    if (
        os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
        or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") != "0"
        or "A100" not in torch.cuda.get_device_name()
        or str(torch.__version__) != "2.9.1+cu126"
    ):
        raise ValueError("requires the original A100 evaluation series")
    c = load_circuit(models, REGISTRY, "VO2", 1, "cuda")
    restore = load_bias if arm == "bias" else restore_vectors
    card = restore(c, weights) if weights is not None else None
    check_arm(card, arm, revision)
    if card is not None:
        verify_checkpoint(checkpoint(weights, card), card, card["identity"])
    return measure(c, card, arm, weights, out, revision, PANELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "out", "weights"):
        p.add_argument("--" + key, type=Path, required=key != "weights")
    p.add_argument("--arm", choices=MODELS, required=True)
    p.add_argument("--revision", required=True)
    print("EVALUATED", perform(**vars(p.parse_args())), flush=True)
