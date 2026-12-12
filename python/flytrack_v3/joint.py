"""Learn bounded changes to both actions from the frozen descending activity.

For graph policies each input has a named bilateral pair. The GRU comparator
partitions its hidden state into the same number of disjoint pools instead.
No simulator state, elapsed time, or environment label is an input.
"""

import math

import numpy as np
import torch
from flytrack_v2.eval.runner import V2Actor
from flytrack_v2.interfaces import policy_step
from flytrack_v2.model import GRUPolicyV2
from torch import nn

PAIRS = ("DNp09", "DNb05", "DNg100", "DNa01", "DNa02", "DNa03")
TAUS = (0.25, 2.0, 6.0)
WIDTH = len(PAIRS) * 2 + 2
INPUTS = WIDTH * (1 + len(TAUS))


def paired_nodes(policy, device):
    if isinstance(policy, GRUPolicyV2):
        return None
    graph = policy.graph
    names = graph.type_names[graph.type_index]
    result = []
    for name in PAIRS:
        for side in (-1, 1):
            ids = np.flatnonzero((names == name) & (graph.side == side))
            if len(ids) != 1:
                raise ValueError(f"Missing unique {name} on side {side}")
            result.append(int(ids[0]))
    return torch.tensor(result, device=device)


def history_features(current, history, mask):
    memories = []
    for prev, tau in zip(history, TAUS, strict=True):
        updated = prev.lerp(current, -math.expm1(-0.05 / tau))
        memories.append(torch.where(mask[:, None], current, updated))
    return torch.cat([current, *[current - old for old in memories]], -1), memories


class JointHead(nn.Module):
    def __init__(self, hidden=64, turn=0.65):
        super().__init__()
        self.turn = turn
        self.register_buffer("center", torch.zeros(INPUTS))
        self.register_buffer("scale", torch.ones(INPUTS))
        self.net = nn.Sequential(
            nn.Linear(INPUTS, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def fit_norm(self, x):
        self.center.copy_(x.double().mean(0))
        self.scale.copy_(x.double().std(0, correction=0).clamp_min(1e-8))

    def forward(self, x):
        z = ((x - self.center) / self.scale).clamp(-7, 7)
        speed, turn = self.net(z).tanh().unbind(-1)
        return torch.stack((x[..., 0] + 2.5 * speed, x[..., 1] + self.turn * turn), dim=-1)


class JointActor(V2Actor):
    def __init__(self, policy, head=None):
        super().__init__(policy)
        self.head = head

    def reset(self, batch, device):
        super().reset(batch, device)
        self.indices = paired_nodes(self.policy, device)
        self.history = [torch.zeros(batch, WIDTH, device=device) for _ in TAUS]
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
            pools = torch.tensor_split(self.central, 2 * len(PAIRS), dim=1)
            rates = torch.stack([t.mean(1) for t in pools], dim=1)
        else:
            rates = self.policy.core.rates(self.central.index_select(1, self.indices))
        left, right = rates[:, ::2], rates[:, 1::2]
        current = torch.cat((latent, (left + right) * 0.5, left - right), dim=1)
        if self.fresh or reset_mask is None:
            reset_mask = current.new_full((len(current),), self.fresh, dtype=torch.bool)
        self.fresh = False
        self.features, self.history = history_features(current, self.history, reset_mask)
        return step.dist.mode() if self.head is None else step.dist.squash(self.head(self.features))
