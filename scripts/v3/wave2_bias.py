"""Isolate the four-vector bias study. Only the registered cell-type bias may move."""

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3 import ppo_bias3
from flytrack_v3 import ppo_wave2 as wave
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    PLASTIC,
    check_anatomy,
    fingerprint,
    frozen_fingerprint,
)
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_factor import EXTRAS, apply_arm, values
from scripts.v3.circuit_io import read
from scripts.v3.circuit_world import DEV


def active(card):
    if not card:
        return False
    info = card["identity"]
    cfg = info["config"]
    if "bias3" in cfg:
        from scripts.v3.circuit_ppo import parameters

        if info.get("algorithm") != ppo_bias3.ALGORITHM or cfg != ppo_bias3.configure(
            parameters(256, 306), cfg["bias3"]["arm"]
        ):
            return False
    elif info.get("algorithm") != wave.ALGORITHM:
        return False
    return cfg["wave2"]["arm"] == "bias" and card["step"] > 20


def verify_bias(saved, card):
    audit = card["audit"]
    initial = card["identity"]["frozen"]
    update = audit["updates"][wave.BIAS]
    replay = card["factor_replay"]
    weights = saved["weights"]
    groups = saved["optimizer"]["param_groups"]
    if (
        not active(card)
        or len(groups) != 4
        or [g.get("relative_rate") for g in groups] != [1.0, 1.0, 1.0, wave.BIAS_RATE]
        or groups[-1]["lr"] != card["last_update"]["actor_lr"] * wave.BIAS_RATE
        or weights[wave.BIAS].shape != wave.BIAS_SHAPE
        or not weights[wave.BIAS].isfinite().all()
        or not 0 < update["changed"] <= wave.BIAS_SHAPE[0]
        or not 0 < update["max_abs"] <= wave.BIAS_RADIUS + 1e-6
        or initial != audit["frozen_after_factor_removal"]
        or initial == audit["actual_nonvector_hash"]
        or audit["neutral"]["frozen"] != audit["actual_nonvector_hash"]
        or audit["neutral"]["dynamics"] != fingerprint({k: weights[k] for k in PLASTIC})
        or set(replay["arms"]) != {"parent", "joint", "extra", "three"}
        or replay["restoration_error"] != 0
        or replay["rescued"] != replay["arms"]["joint"]
    ):
        raise ValueError("bias provenance, optimizer or rescue failed")
    for key, scores in card["replay"]["strata"].items():
        if (
            scores["before"] != replay["arms"]["parent"][key]
            or scores["after"] != replay["arms"]["joint"][key]
        ):
            raise ValueError("bias was not included in full core rollback")


@torch.no_grad()
def install_bias(circuit, card, weights):
    """The initial hash includes the original bias. Verify it before any replacement."""
    p = circuit.policy
    info = card["identity"]
    if (
        not active(card)
        or info["config"]["wave2"] != wave.recipe("bias")
        or EXTRAS[wave.BIAS] != (wave.BIAS_SHAPE[0], wave.BIAS_RATE, wave.BIAS_RADIUS)
        or p.config.init_seed != 1
        or p.variant != "VO2"
        or info["parent"] != circuit.parent_digest
        or info["seed"] != 1
        or info["variant"] != "VO2"
        or info["protocol"] != file_sha256(DEV)
        or info["world_version"] != WORLD_VERSION
        or info["frozen_version"] != FROZEN_VERSION
        or info["frozen"] != circuit.initial_frozen
        or frozen_fingerprint(p) != circuit.initial_frozen
        or fingerprint(weights) != card["dynamics"]
        or card["step"] != card["audit"]["step"]
    ):
        raise ValueError("unregistered bias comparison")
    origin = values(p, wave.BIAS)
    try:
        apply_arm(p, wave.BIAS, origin, weights, "joint")
        check_anatomy(p)
        if frozen_fingerprint(p) != card["audit"]["actual_nonvector_hash"]:
            raise ValueError("wrong bias or altered readout")
    except Exception:
        apply_arm(p, wave.BIAS, origin, origin, "joint")
        raise
    # This reference exists only for bytewise audit. No actor input or extra state.
    circuit.wave2_original_bias = origin[wave.BIAS]


def load_bias(circuit, folder):
    card = read(folder / "model_card.json")
    if file_sha256(folder / "vectors.pt") != card["vectors"]:
        raise ValueError("wrong bias vectors digest")
    tensors = torch.load(folder / "vectors.pt", map_location="cpu", weights_only=True)
    install_bias(circuit, card, tensors)
    return card


@torch.no_grad()
def evaluation_key(circuit, card):
    """Hash all four coordinates together. Restore the bias to check the same frozen bytes."""
    p = circuit.policy
    joint = values(p, wave.BIAS)
    state = joint[wave.BIAS]
    actual = frozen_fingerprint(p)
    audit = card["audit"]
    if (
        not active(card)
        or card["step"] != 306
        or card["identity"]["config"]["wave2"] != wave.recipe("bias")
        or card["identity"]["parent"] != circuit.parent_digest
        or card["identity"]["frozen"] != circuit.initial_frozen
        or not hasattr(circuit, "wave2_original_bias")
        or p.variant != "VO2"
        or p.config.init_seed != 1
        or fingerprint(joint) != card["dynamics"]
        or actual != audit["actual_nonvector_hash"]
        or actual == circuit.initial_frozen
        or audit["neutral"]["frozen"] != actual
        or audit["neutral"]["dynamics"] != fingerprint({k: joint[k] for k in PLASTIC})
    ):
        raise ValueError("unqualified cell-type bias evaluation")
    try:
        p.core.bias.copy_(circuit.wave2_original_bias)
        common = frozen_fingerprint(p)
    finally:
        p.core.bias.copy_(state)
    if (
        common != circuit.initial_frozen
        or common != audit["frozen_after_factor_removal"]
        or frozen_fingerprint(p) != actual
    ):
        raise ValueError("unmatched fixed weights after restoring the bias")
    return dict(
        variant="VO2-development",
        dynamics=card["dynamics"],
        bias_audit=dict(nonvector=actual, restored=common, parameter=wave.BIAS),
    )
