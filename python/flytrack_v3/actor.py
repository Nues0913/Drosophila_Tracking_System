"""Speed adaptation reads descending neurons. No simulator or teacher imports."""

from __future__ import annotations

import math

import numpy as np
import torch
from flytrack_v2.eval.runner import V2Actor
from flytrack_v2.interfaces import policy_step
from flytrack_v2.model import GRUPolicyV2
from torch import Tensor, nn

TYPES = ("DNp09", "DNb05", "DNg100")
WIDTH = 8
INPUTS = 3 * WIDTH
MODES = ("temporal", "instant", "without_dng100")


def bilateral_indices(graph, device):
    names = graph.type_names[graph.type_index]
    pairs = []
    for name in TYPES:
        pair = [np.flatnonzero((names == name) & (graph.side == s)) for s in (-1, 1)]
        if any(len(ids) != 1 for ids in pair):
            raise ValueError(f"Expected a single bilateral pair for {name}")
        pairs.extend(int(ids[0]) for ids in pair)
    return torch.tensor(pairs, device=device)


def symmetric_features(rates: Tensor, latent: Tensor) -> Tensor:
    pairs = rates.reshape(-1, len(TYPES), 2)
    diff = (pairs[:, :, 0] - pairs[:, :, 1]).abs()
    return torch.cat((pairs.mean(-1), diff, latent[:, :1], latent[:, 1:].abs()), dim=-1)


def temporal_features(current, previous, reset, dt=0.05):
    history = []
    for state, tau in zip(previous, (0.25, 2.0), strict=True):
        updated = state.lerp(current, -math.expm1(-dt / tau))
        history.append(torch.where(reset[:, None], current, updated))
    features = torch.cat((current, current - history[0], current - history[1]), dim=-1)
    return features, history


class SpeedHead(nn.Module):
    """An identity initialization and bounded residual on the speed logit."""

    def __init__(self, mode="temporal"):
        super().__init__()
        if mode not in MODES:
            raise ValueError("unknown feature set")
        self.mode = mode
        mask = torch.ones(3, WIDTH)
        if mode == "instant":
            mask[1:] = 0
        elif mode == "without_dng100":
            mask[:, [2, 5]] = 0
        self.register_buffer("mask", mask.flatten(), persistent=False)
        self.register_buffer("center", torch.zeros(INPUTS))
        self.register_buffer("scale", torch.ones(INPUTS))
        self.net = nn.Sequential(nn.Linear(INPUTS, 24), nn.Tanh(), nn.Linear(24, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def fit_norm(self, features):
        self.center.copy_(features.double().mean(0))
        self.scale.copy_(features.double().std(0, correction=0).clamp_min(1e-8))

    def forward(self, features):
        z = ((features - self.center) / self.scale).clamp(-6, 6) * self.mask
        return features[..., 6] + 2 * self.net(z).squeeze(-1).tanh()


class TransferActor(V2Actor):
    def __init__(self, policy, head=None):
        super().__init__(policy)
        self.head = head

    def reset(self, batch, device):
        super().reset(batch, device)
        self.indices = (
            None
            if isinstance(self.policy, GRUPolicyV2)
            else bilateral_indices(self.policy.graph, device)
        )
        self.history = [torch.zeros(batch, WIDTH, device=device) for _ in range(2)]
        self.fresh = True

    @torch.no_grad()
    def act(self, obs, reset_mask):
        if set(obs) != {"vision", "odor", "wind", "valid"}:
            raise ValueError("actor accepts only contracted observations")
        step, self.sensory, _ = policy_step(
            self.policy, obs, self.sensory, self.central, reset_mask
        )
        self.central = step.central_state
        latent = step.dist.mean
        if self.indices is None:
            # Six fixed, disjoint pools of the comparator's own hidden state.
            pools = torch.tensor_split(self.central, 6, dim=1)
            raw = torch.stack([pool.mean(1) for pool in pools], dim=1)
            current = torch.cat((raw, latent[:, :1], latent[:, 1:].abs()), -1)
        else:
            rates = self.policy.core.rates(self.central.index_select(1, self.indices))
            current = symmetric_features(rates, latent)
        if self.fresh or reset_mask is None:
            reset_mask = current.new_full((len(current),), self.fresh, dtype=torch.bool)
        self.fresh = False
        self.features, self.history = temporal_features(current, self.history, reset_mask)
        if self.head is None:
            return step.dist.mode()
        return step.dist.squash(torch.stack((self.head(self.features), latent[:, 1]), dim=1))
