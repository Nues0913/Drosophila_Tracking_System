"""Offline action regression and checksummed reload of a joint V3 readout."""

import json
from pathlib import Path

import torch

from .joint import JointHead
from .train import sha256


def load_joint(folder, backbone):
    folder = Path(folder)
    card = json.loads((folder / "model_card.json").read_text())
    settings = card["settings"]
    if settings["backbone"] != backbone or sha256(folder / "head.pt") != card["weights"]:
        raise ValueError("wrong backbone or corrupt joint head")
    if settings["actor_source"] != sha256(Path(__file__).with_name("joint.py")):
        raise ValueError("joint actor implementation changed")
    head = JointHead(settings["hidden"], settings["turn"])
    head.load_state_dict(torch.load(folder / "head.pt", weights_only=True, map_location="cpu"))
    if not all(t.isfinite().all() for t in head.state_dict().values()) or (head.scale <= 0).any():
        raise ValueError("invalid joint head")
    return head.eval()
