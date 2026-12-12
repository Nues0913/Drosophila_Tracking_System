"""Portable, checksummed V3 speed-head bundles and the ROS-independent runtime adapter."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from flytrack_v2.model import GRUPolicyV2, load_policy
from torch import nn

from .actor import WIDTH, TransferActor, bilateral_indices
from .train import load_head, sha256


def export_bundle(backbone, head, out):
    """Only copy the deployment files. Optimizer state and training traces stay local."""
    policy = load_policy(backbone)
    parent_hash = sha256(backbone / "SHA256SUMS")
    load_head(head, parent_hash)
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
    head = load_head(folder / "readout", parent_hash)
    return RuntimeAdapter(policy, head).to(device).eval(), policy.contract, card


class RuntimeAdapter(nn.Module):
    """Use the same actor as evaluation, with all history owned by a single runtime."""

    def __init__(self, policy, head):
        super().__init__()
        self.policy, self.head = policy, head
        if isinstance(policy, GRUPolicyV2):
            nodes = torch.arange(policy.central_state_size)
            indices = None
        else:
            nodes = torch.tensor(policy.graph.node_ids, dtype=torch.int64)
            indices = bilateral_indices(policy.graph, "cpu")
        self.register_buffer("node_ids", nodes, persistent=False)
        self.register_buffer("indices", indices, persistent=False)

    def initial_state(self, batch_size, device):
        return (
            self.policy.initial_sensory_state(batch_size, device),
            self.policy.initial_central_state(batch_size, device),
            [torch.zeros(batch_size, WIDTH, device=device) for _ in range(2)],
            True,
        )

    @torch.no_grad()
    def forward(self, obs, state):
        obs = dict(obs)
        if obs["valid"].size(-1) == 3 and "wind" not in obs:
            valid = obs["valid"]
            obs["valid"] = torch.cat((valid, torch.zeros_like(valid[:, :1])), dim=1)
            obs["wind"] = valid.new_zeros(len(valid), 2)
        actor = TransferActor(self.policy, self.head)
        actor.indices = self.indices
        actor.sensory, actor.central, actor.history, actor.fresh = state
        action = actor.act(obs, None)
        state = (actor.sensory, actor.central, actor.history, actor.fresh)
        core = getattr(self.policy, "core", None)
        return action, state, core.rates(actor.central) if core is not None else actor.central
