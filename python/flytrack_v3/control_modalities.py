"""Registered sensor restrictions for the two matched modality controls.

The actor's frozen V2 encoder already enforces these masks. Also apply
them to the training-only labels, chemistry pairs and loss groups.
"""

from __future__ import annotations

import torch

MODALITIES = ("V2", "O2")


def restrictions(parent):
    if parent not in MODALITIES:
        return {}
    return {
        "modality_control": {
            "version": "fixed-conflict-modalities-v1",
            "valid_channels": [parent == "V2"] * 2 + [parent == "O2"] * 2,
            "visible_teacher": "paper",
            "occluded_teacher": "masked-observations",
            "conflict_events": "none" if parent == "V2" else "valid-chemistry",
        }
    }


def mask_observations(obs, parent):
    if parent not in MODALITIES:
        return obs
    if obs["valid"].shape[-1] != 4:
        raise ValueError("modality controls require four flags")
    valid = obs["valid"].clone()
    result = dict(obs, valid=valid)
    if parent == "V2":
        valid[..., 2:] = 0
        for key in ("odor", "wind"):
            result[key] = torch.zeros_like(obs[key])
    else:
        valid[..., :2] = 0
        result["vision"] = torch.zeros_like(obs["vision"])
    return result


def validate_mask(sample, parent):
    if parent not in MODALITIES:
        return
    flags = sample["code"][..., -4:]
    if flags.size(-1) != 4:
        raise ValueError("invalid modality flags")
    if parent == "V2":
        if (
            flags[..., 2:].any()
            or sample["odor_valid"].any()
            or sample["raw_odor"].any()
            or sample["chemical"].any()
            or (sample["case"] == 1).any()
            or (sample["case_pair"] == 1).any()
        ):
            raise ValueError("chemical signal in vision control")
    elif flags[..., :2].any():
        raise ValueError("visual signal in odor control")
