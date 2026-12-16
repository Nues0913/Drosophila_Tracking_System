"""Matched A100 performance-only grid. No mechanism stimuli or extra policy outputs."""

import argparse
import os
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3 import ppo_bias3 as study
from flytrack_v3.circuit import load_circuit
from flytrack_v3.deterministic import disable_tf32

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_factor import checkpoint
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_ppo import parameters, verify_checkpoint
from scripts.v3.step2_eval import measure
from scripts.v3.step2_report import require
from scripts.v3.wave2_bias import active, load_bias
from scripts.v3.wave2_eval import A3, PARENT_REVISION, check_arm
from scripts.v3.wave2_eval import PANELS as OLD

PANELS = {**OLD, study.HOLDOUT: OLD[1000]}
CONTROLS = ("vo2", "a3", "bias")
PRIOR = "8c6d7291eae997f35c88735be60bb6692c96fb3e"
PINS = {
    "a3": ("e52d92eb9c27313c21c4f14cba3bc1101b2ba1f4645a658b2f53d5227c9caf52", study.REFERENCE, A3),
    "bias": (
        "81f5e8990480141d3640fbc52c6bf93c6b9b505af1ff775b4141e6f51dbd24ec",
        "0461d88c6a41adb800fdf7a6796ab68bc0b9da029aa58f863a6897bc4cb1f8b9",
        "e7204826d7c87891d4749ed8ee0482a22fdcb8187b792d097f98647fb14e17fd",
    ),
}


def verify_card(card, arm, rev):
    if arm in CONTROLS:
        check_arm(card, arm, PARENT_REVISION if arm == "a3" else PRIOR)
        if arm != "vo2":
            require(
                (card["vectors"], card["checkpoint"]) == PINS[arm][1:], "changed frozen comparator"
            )
        return
    require(arm in study.ARMS and active(card), "wrong bias treatment")
    meta = card["identity"]
    require(
        meta["algorithm"] == study.ALGORITHM
        and meta["revision"] == rev
        and meta["config"] == study.configure(parameters(256, 306), arm)
        and meta["seed"] == 1
        and meta["variant"] == "VO2"
        and meta["collection_seed"] == 1240100000
        and meta["kl_reference"]["mode"] == "vo2"
        and card["env_steps"] == 10027008
        and card["step"] == 306
        and card["audit"]["signed_graph_unchanged"]
        and card["audit"]["neutral"]["eligible"]
        and card["audit"]["neutral"]["finite_64s"]
        and card["privilege_check"]["privileged_removed"]
        and card["privilege_check"]["action_error"] == 0
        and all(
            card[k]["restoration_error"] == 0 for k in ("replay", "stage1_replay", "factor_replay")
        ),
        "ineligible final comparison",
    )


def restore(c, arm, folder, revision):
    if arm == "vo2":
        require(folder is None, "VO2 cannot take new weights")
        return None
    require(folder is not None, "missing endpoint")
    if arm in PINS:
        require(
            file_sha256(folder / "model_card.json") == PINS[arm][0]
            and file_sha256(folder / "vectors.pt") == PINS[arm][1],
            "corrupt immutable control",
        )
    card = restore_vectors(c, folder) if arm == "a3" else load_bias(c, folder)
    verify_card(card, arm, revision)
    if arm not in CONTROLS:
        verify_checkpoint(checkpoint(folder, card), card, card["identity"])
    return card


@torch.no_grad()
def run(models, arm, out, revision, weights=None):
    torch.set_num_threads(1)
    disable_tf32()
    require(
        "A100" in torch.cuda.get_device_name()
        and str(torch.__version__) == "2.9.1+cu126"
        and os.environ.get("NVIDIA_TF32_OVERRIDE") == "0"
        and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "0",
        "wrong A100 or torch profile",
    )
    c = load_circuit(models, REGISTRY, "VO2", 1, "cuda")
    card = restore(c, arm, weights, revision)
    return measure(c, card, arm, weights, out, revision, PANELS, performance_only=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "weights", "out"):
        ap.add_argument("--" + name, type=Path, required=name != "weights")
    ap.add_argument("--arm", choices=(*CONTROLS, *study.ARMS), required=True)
    ap.add_argument("--revision", required=True)
    print("EVALUATED", run(**vars(ap.parse_args())), flush=True)
