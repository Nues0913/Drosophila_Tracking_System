"""Recurrent V3 action readout. Only observations and causal neural activity enter it.

Supplementary retinotopic fields and chemical receptor features are engineering
hypotheses. This is a hybrid controller and does not attribute all effects to the
connectome. In particular the exact same receptor features enter all controls
subject to the V2 modality masks.
"""

import numpy as np
import torch
from flytrack_core.sensing.hex_eye import compute_directions
from flytrack_v2.eval.runner import V2Actor
from flytrack_v2.interfaces import policy_step
from torch import nn

from .joint import PAIRS, paired_nodes

NEURAL = 2 + 2 * len(PAIRS)
VISUAL = 20
CHEMICAL = 10
INPUTS = NEURAL + VISUAL + CHEMICAL


def visual_bank(contract, device):
    """Bilateral ON fields with fixed sensitivity and overlapping azimuth bins."""
    yaw, pitch = np.moveaxis(compute_directions(contract), -1, 0)
    yaw = yaw.reshape(-1, 1)
    vertical = np.exp(-0.5 * (pitch.reshape(-1, 1) / 0.24) ** 2)
    centers = np.deg2rad([-95, -75, -55, -40, -28, -18, -10, -5, 0, 5, 10, 18, 28, 40, 55, 75, 95])
    widths = np.deg2rad([14, 14, 12, 10, 8, 7, 6, 6, 6, 6, 6, 7, 8, 10, 12, 14, 14])
    localized = np.exp(-0.5 * ((yaw - centers) / widths) ** 2)
    # The last three columns are broad receptive fields, not decoded angles.
    fields = np.concatenate((localized, np.ones_like(yaw), np.sin(yaw), np.tanh(6 * yaw)), axis=1)
    return torch.as_tensor((fields * vertical).astype(np.float32), device=device)


def receptors(obs, code, bank):
    """The last four V2 code columns include modality, freshness and finite masks."""
    valid = code[:, -4:] > 0.5
    visual = torch.where(valid[:, :2, None], obs["vision"], 0.0).flatten(1)
    on = (visual - 0.50).clamp(0.0, 0.5)
    fields = on @ bank
    strength = fields[:, -3:-2]
    vision = torch.cat((torch.log1p(fields[:, :-2]), fields[:, -2:] / (strength + 0.25)), 1)
    odor = torch.where(valid[:, 2:3], obs["odor"], 0.0).clamp(0.0, 1e6)
    wind = torch.where(valid[:, 3:4], obs["wind"], 0.0).clamp(-5, 5)
    logc = odor.clamp_min(1e-15).log()
    ratio = (logc[:, 0:1] - logc[:, 1:2]).clamp(-4, 4)
    # Treat the non-detect floor symmetrically. A single zero does not yield +/-inf.
    mean = odor.mean(1, keepdim=True)
    chemical = torch.cat(
        (logc, ratio, ratio.tanh(), torch.log1p(20 * mean), (mean * 4).tanh(), wind, code[:, -2:]),
        dim=1,
    )
    return torch.cat((vision, chemical), dim=1)


def features(policy, central, latent, indices, obs, code, bank):
    if indices is None:
        pools = torch.tensor_split(central, 2 * len(PAIRS), dim=1)
        rates = torch.stack([t.mean(1) for t in pools], dim=1)
    else:
        rates = policy.core.rates(central.index_select(1, indices))
    left, right = rates[:, ::2], rates[:, 1::2]
    return torch.cat(
        (latent, (left + right) * 0.5, left - right, receptors(obs, code, bank)), dim=1
    )


class MemoryHead(nn.Module):
    """Train a recurrent readout of a frozen circuit, with no internal clock."""

    def __init__(self, hidden=48, residual=0.2, mode="all"):
        super().__init__()
        if hidden < 1 or not 0 <= residual <= 1 or mode not in {"all", "neural", "receptors"}:
            raise ValueError("invalid readout settings")
        self.hidden = hidden
        self.residual = 0.0 if mode == "receptors" else residual
        self.mode = mode
        self.register_buffer("center", torch.zeros(INPUTS))
        self.register_buffer("scale", torch.ones(INPUTS))
        self.encoder = nn.Sequential(nn.Linear(INPUTS, hidden), nn.SiLU())
        self.memory = nn.GRU(hidden, hidden, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.SiLU(), nn.Linear(hidden, 2))

    def fit_norm(self, x):
        self.center.copy_(x.double().mean(0))
        self.scale.copy_(x.double().std(0, correction=0).clamp_min(1e-7))

    def forward(self, x, state):
        z = ((x - self.center) / self.scale).clamp(-6, 6)
        if self.mode == "neural":
            z = torch.cat((z[..., :NEURAL], torch.zeros_like(z[..., NEURAL:])), dim=-1)
        if self.mode == "receptors":
            z = torch.cat((torch.zeros_like(z[..., :NEURAL]), z[..., NEURAL:]), dim=-1)
        encoded = self.encoder(z)
        trajectory, state = self.memory(encoded, state)
        correction = self.readout(torch.cat((trajectory, encoded), dim=-1))
        return correction + self.residual * x[..., :2].clamp(-4, 4), state


class MemoryActor(V2Actor):
    def __init__(self, policy, head=None):
        super().__init__(policy)
        self.head = head

    def reset(self, batch, device):
        super().reset(batch, device)
        self.indices = paired_nodes(self.policy, device)
        self.bank = visual_bank(self.policy.contract, device)
        self.hidden = (
            None if self.head is None else torch.zeros(1, batch, self.head.hidden, device=device)
        )

    @torch.no_grad()
    def act(self, obs, reset_mask):
        if set(obs) != {"vision", "odor", "wind", "valid"}:
            raise ValueError("actor accepts only contracted observations")
        step, self.sensory, code = policy_step(
            self.policy, obs, self.sensory, self.central, reset_mask
        )
        self.central = step.central_state
        self.features = features(
            self.policy, self.central, step.dist.mean, self.indices, obs, code, self.bank
        )
        if self.head is None:
            return step.dist.mode()
        if reset_mask is not None:
            self.hidden = torch.where(reset_mask[None, :, None], 0.0, self.hidden)
        logits, self.hidden = self.head(self.features[:, None, :], self.hidden)
        return step.dist.squash(logits[:, 0, :])
