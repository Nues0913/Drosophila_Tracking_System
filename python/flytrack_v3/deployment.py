"""Portable, checksummed V3 readout bundles and the ROS-independent runtime adapter."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from flytrack_v2.model import GRUPolicyV2, load_policy
from torch import nn

from .actor import WIDTH, TransferActor, bilateral_indices
from .distill import load_joint
from .joint import TAUS, JointActor, JointHead, paired_nodes
from .joint import WIDTH as JOINT_WIDTH
from .learn import load_memory
from .memory import MemoryActor, MemoryHead, visual_bank
from .train import load_head, sha256


def _load_readout(folder, backbone, kind):
    if kind == "memory":
        return load_memory(folder, backbone)
    if kind == "speed":
        return load_head(folder, backbone)
    if kind == "joint":
        return load_joint(folder, backbone)
    raise ValueError("unrecognized V3 readout")


def export_bundle(backbone, head, out):
    """Only copy the deployment files. Optimizer state and training traces stay local."""
    policy = load_policy(backbone)
    parent_hash = sha256(backbone / "SHA256SUMS")
    report = json.loads((head / "model_card.json").read_text())
    kind = "joint" if "hidden" in report["settings"] else "speed"
    if report["settings"].get("recipe") == "memory":
        kind = "memory"
    loaded = _load_readout(head, parent_hash, kind)
    count = sum(p.numel() for p in loaded.parameters())
    if count != report["parameters"]:
        raise ValueError("incorrect readout parameter count")
    out.mkdir(parents=True, exist_ok=False)
    (out / "base").mkdir()
    (out / "readout").mkdir()
    for name in (
        "graph.npz",
        "frontend.npz",
        "input_norm.npz",
        "model_card.json",
        "sensor_contract.json",
        "weights.pt",
        "SHA256SUMS",
    ):
        src = backbone / name
        if src.is_file():
            shutil.copyfile(src, out / "base" / name)
    for name in ("head.pt", "model_card.json"):
        shutil.copyfile(head / name, out / "readout" / name)
    card = {
        "spec_version": "v3",
        "schema_version": 1,
        "readout": kind,
        "trainable_parameters": count,
        "frozen_parameters": sum(p.numel() for p in policy.parameters()),
        "variant": policy.variant[:-1] + "3",
        "provenance": {
            "train_seed": policy.config.init_seed,
            "readout_seed": json.loads((head / "model_card.json").read_text())["settings"]["seed"],
        },
        "base_manifest": parent_hash,
        "head_card": sha256(out / "readout/model_card.json"),
        "sensor_contract": policy.contract.sha256(),
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2) + "\n")
    (out / "SHA256SUMS").write_text(sha256(out / "model_card.json") + "  model_card.json\n")
    return card


def load_bundle(folder, device="cpu"):
    folder = Path(folder)
    card_path = folder / "model_card.json"
    if (folder / "SHA256SUMS").read_text().strip() != sha256(card_path) + "  model_card.json":
        raise ValueError("V3 model card checksum failed")
    card = json.loads(card_path.read_text())
    parent_hash = sha256(folder / "base/SHA256SUMS")
    if (
        card["spec_version"] != "v3"
        or card["schema_version"] != 1
        or card["base_manifest"] != parent_hash
        or card["head_card"] != sha256(folder / "readout/model_card.json")
    ):
        raise ValueError("invalid V3 model bundle")
    policy = load_policy(folder / "base", device=device).eval()
    if (
        card["sensor_contract"] != policy.contract.sha256()
        or card["variant"] != policy.variant[:-1] + "3"
        or card.get("provenance", {}).get("train_seed") != policy.config.init_seed
        or card["provenance"]["readout_seed"]
        != json.loads((folder / "readout/model_card.json").read_text())["settings"]["seed"]
    ):
        raise ValueError("inconsistent V3 sensor contract or variant")
    head = _load_readout(folder / "readout", parent_hash, card.get("readout", "speed"))
    for key, mod in (("trainable_parameters", head), ("frozen_parameters", policy)):
        if key in card and card[key] != sum(p.numel() for p in mod.parameters()):
            raise ValueError(f"inconsistent {key}")
    return RuntimeAdapter(policy, head).to(device).eval(), policy.contract, card


class RuntimeAdapter(nn.Module):
    """Use the same actor as evaluation, with all history owned by a single runtime."""

    def __init__(self, policy, head):
        super().__init__()
        self.policy, self.head = policy, head
        self.joint = isinstance(head, JointHead)
        self.memory = isinstance(head, MemoryHead)
        if self.memory:
            self.register_buffer("bank", visual_bank(policy.contract, "cpu"), persistent=False)
        if isinstance(policy, GRUPolicyV2):
            nodes = torch.arange(policy.central_state_size)
            indices = None
        else:
            nodes = torch.tensor(policy.graph.node_ids, dtype=torch.int64)
            indices = (
                paired_nodes(policy, "cpu")
                if self.joint or self.memory
                else bilateral_indices(policy.graph, "cpu")
            )
        self.register_buffer("node_ids", nodes, persistent=False)
        self.register_buffer("indices", indices, persistent=False)

    def initial_state(self, batch_size, device):
        if self.memory:
            return (
                self.policy.initial_sensory_state(batch_size, device),
                self.policy.initial_central_state(batch_size, device),
                torch.zeros(1, batch_size, self.head.hidden, device=device),
            )
        return (
            self.policy.initial_sensory_state(batch_size, device),
            self.policy.initial_central_state(batch_size, device),
            [
                torch.zeros(batch_size, JOINT_WIDTH if self.joint else WIDTH, device=device)
                for _ in range(len(TAUS) if self.joint else 2)
            ],
            True,
        )

    @torch.no_grad()
    def forward(self, obs, state):
        obs = dict(obs)
        if obs["valid"].size(-1) == 3 and "wind" not in obs:
            valid = obs["valid"]
            obs["valid"] = torch.cat((valid, torch.zeros_like(valid[:, :1])), dim=1)
            obs["wind"] = valid.new_zeros(len(valid), 2)
        if self.memory:
            actor = MemoryActor(self.policy, self.head)
            actor.indices, actor.bank = self.indices, self.bank
            actor.sensory, actor.central, actor.hidden = state
            action = actor.act(obs, None)
            state = (actor.sensory, actor.central, actor.hidden)
        else:
            actor = (JointActor if self.joint else TransferActor)(self.policy, self.head)
            actor.indices = self.indices
            actor.sensory, actor.central, actor.history, actor.fresh = state
            action = actor.act(obs, None)
            state = (actor.sensory, actor.central, actor.history, actor.fresh)
        core = getattr(self.policy, "core", None)
        return action, state, core.rates(actor.central) if core is not None else actor.central
