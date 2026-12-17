"""Locked VO2 and conflict references for the fixed-readout pursuit trials."""

import argparse
import os
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3 import ppo_recovery as trial
from flytrack_v3.circuit import load_circuit
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.ppo_wave import DYNAMICS

from scripts.v3.bias3_eval import PANELS as PRIOR
from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_factor import checkpoint
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_ppo import parameters, verify_checkpoint
from scripts.v3.step2_eval import measure
from scripts.v3.step2_report import require
from scripts.v3.step2_verify import audit_replay
from scripts.v3.wave2_eval import check_arm

PANELS = {**PRIOR, trial.HOLDOUT: PRIOR[1000]}
CONTROLS = ("vo2", "conflict")
MODELS = (*CONTROLS, *trial.ARMS)
CONFLICT_REVISION = "8c6d7291eae997f35c88735be60bb6692c96fb3e"
CONFLICT = {
    "model_card.json": "a92b860583761a001335f177c9f738948de218719f5ee4034cab8430f06a6755",
    "vectors.pt": "de1316d125fd0c45598b23f59d37e5a6993136630e59ececea9bbd62b34d72f5",
    "checkpoint.pt": "1b755be9245252ddd41304d50dfaec2f127be2d6dba9992b4864f1c22f338336",
}


def verify_card(card, arm, revision, step=306):
    if arm in CONTROLS:
        require(step == 306, "unexpected partial reference")
        check_arm(card, arm, CONFLICT_REVISION)
        if arm == "conflict":
            require(
                card["checkpoint"] == CONFLICT["checkpoint.pt"]
                and card["vectors"] == CONFLICT["vectors.pt"],
                "wrong development reference",
            )
        return
    require(arm in trial.ARMS and step in (20, 96, 192, 288, 306), "unregistered training endpoint")
    meta = card["identity"]
    audit = card["audit"]
    require(
        meta["algorithm"] == trial.ALGORITHM
        and meta["revision"] == revision
        and meta["config"] == trial.configure(parameters(256, 306), arm)
        and meta["variant"] == "VO2"
        and meta["seed"] == 1
        and meta["original"] == DYNAMICS
        and meta["collection_seed"] == 1_240_100_000
        and meta["kl_reference"]["mode"] == "vo2"
        and card["step"] == audit["step"] == step
        and card["env_steps"] == 32768 * step
        and audit["signed_graph_unchanged"]
        and audit["neutral"]["eligible"]
        and audit["neutral"]["finite_64s"]
        and audit["neutral"]["frozen"] == meta["frozen"]
        and audit["neutral"]["dynamics"] == card["dynamics"]
        and card["privilege_check"]["privileged_removed"]
        and card["privilege_check"]["steps"] == 32
        and card["privilege_check"]["action_error"] == 0
        and "factor_replay" not in card,
        "invalid recovery trial or non-core intervention",
    )
    audit_replay(card)
    if step == 20:
        require(
            card["actor_steps"] == 0
            and card["critic_steps"] == 640
            and card["dynamics"] == DYNAMICS,
            "nonmatching critic warmup",
        )
    else:
        require(card["actor_steps"] > 0 and card["dynamics"] != DYNAMICS, "empty actor training")


def restore(c, arm, weights, revision):
    require(
        arm in MODELS and (weights is None) == (arm == "vo2"),
        "unregistered evaluation or missing endpoint",
    )
    if arm == "vo2":
        return None
    if arm == "conflict":
        # Its full training snapshot is audited locally before packaging.
        for k in ("model_card.json", "vectors.pt"):
            require(file_sha256(weights / k) == CONFLICT[k], "corrupt fixed reference")
    card = restore_vectors(c, weights)
    verify_card(card, arm, revision)
    if arm not in CONTROLS:
        verify_checkpoint(checkpoint(weights, card), card, card["identity"])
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
        "wrong A100/TF32 configuration",
    )
    c = load_circuit(models, REGISTRY, "VO2", 1, "cuda")
    card = restore(c, arm, weights, revision)
    return measure(c, card, arm, weights, out, revision, PANELS, performance_only=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "weights", "out"):
        ap.add_argument("--" + name, type=Path, required=name != "weights")
    ap.add_argument("--arm", choices=MODELS, required=True)
    ap.add_argument("--revision", required=True)
    print("EVALUATED", run(**vars(ap.parse_args())), flush=True)
