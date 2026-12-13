"""Bounded plasticity on existing synapses and cell-type membrane timescales.

Only the core is differentiated. The 52 special gain labels use gain_delta
instead of also updating the same coordinate in gain_theta.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .chemistry import ACTIVITY, DELAY, WINDOW, latents, replay
from .circuit import PLASTIC, changes, check_anatomy, frozen_fingerprint
from .stability import SynapticBudget, stability


@dataclass(frozen=True)
class Fit:
    seed: int = 6201
    batch: int = 64
    lr: float = 0.0002
    chemical_factor: float = 4.0
    tau_factor: float = 3.0
    max_delta: float = 0.25
    chemical_radius: float = 20.0
    tau_radius: float = 10.0
    turn: float = 0.25
    anchor: float = 0.5
    gap: float = 0.95
    risk: float = 1.0
    teacher: str = "paper"
    row_cap: float = 0.0
    pair_weight: float = 10.0
    burn: int = 16
    delay: int = DELAY
    activity: float = ACTIVITY
    visible_kl: float = 0.0
    turn_scale: str = "inherited"
    visible_huber: float = 0.0
    coordinates: str = "vectors"
    join_blocks: int = 1

    def __post_init__(self):
        if (
            not 1 <= self.batch <= 1024
            or not 0 < self.lr <= 0.01
            or not 0 < self.max_delta <= 1
            or not 0 <= self.turn <= 10
            or not 0 <= self.anchor <= 100
            or not 0 <= self.risk <= 10
            or not 0.45 <= self.gap <= 1.5
            or not 0 <= self.chemical_factor <= 20
            or not 0 <= self.tau_factor <= 10
            or self.teacher != "paper"
            or (self.row_cap != 0.0 and not 0.97 <= self.row_cap <= 0.999)
            or not 0 <= self.pair_weight <= 10
            or not 0 < self.chemical_radius <= 24.0
            or not 0 < self.tau_radius <= 12.0
            or not 16 <= self.burn <= 160
            or not 0 < self.delay < WINDOW
            or self.activity != ACTIVITY
            or not 0 <= self.visible_kl <= 128
            or self.turn_scale not in ("inherited", "initial")
            or self.visible_huber not in (0.0, 1.0)
            or self.coordinates not in ("vectors", "tau")
            or (
                self.coordinates == "tau"
                and (self.chemical_factor or not self.tau_factor or self.row_cap)
            )
            or type(self.join_blocks) is not int
            or self.join_blocks not in (1, 3)
        ):
            raise ValueError("invalid plasticity settings")


def imitation_nll(latent, truth, log_std, scale, initial, *, robust_mask=None):
    """Vary only the teacher's turn precision. Leave the actor and its KL untouched."""
    if log_std.shape != (2,) or latent.shape != truth.shape or latent.shape[-1] != 2:
        raise ValueError("expected speed and turn pairs")
    std = log_std.detach()
    if scale == "initial":
        std = torch.stack((std[0], std.new_tensor(initial)))
    elif scale != "inherited":
        raise ValueError("unknown teacher turn scale")
    z = (latent - truth.detach()) * (-std).exp()
    cost = 0.5 * z.square()
    if robust_mask is not None:
        if robust_mask.shape != z.shape[:-1] or robust_mask.dtype != torch.bool:
            raise ValueError("expected a boolean training mask")
        bounded = nn.functional.huber_loss(z, torch.zeros_like(z), reduction="none", delta=1.0)
        cost = torch.where(robust_mask[..., None], bounded, cost)
    return (cost + std + 0.5 * math.log(2 * math.pi)).sum(-1)


def visible_kl(latent, reference, log_std, live, occluded):
    """KL to the unmodified parent on live visible steps, with fixed variance."""
    if (
        latent.shape != reference.shape
        or latent.shape != (*live.shape, 2)
        or log_std.shape != (2,)
        or occluded.shape != live.shape
        or live.dtype != torch.bool
        or occluded.dtype != torch.bool
    ):
        raise ValueError("unexpected visible retention batch")
    mask = live & ~occluded
    error = torch.where(mask[..., None], latent - reference.detach(), 0.0)
    return 0.5 * (error * (-log_std.detach()).exp()).square().sum() / mask.sum().clamp_min(1)


def sequence(p, code, initial):
    """Replay the encoded observations through the same complete recurrent core."""
    voltage = initial
    predictions = []
    for sensory in code.unbind(1):
        step = p.forward_code(sensory, voltage)
        voltage = step.central_state
        predictions.append(step.dist.mode())
    return torch.stack(predictions, 1)


def imitation(predicted, label, original, weights, cfg):
    def distance(y):
        delta = predicted - y
        return (delta[..., 0] / 0.25).square() + cfg.turn * (delta[..., 1] / 1.5).square()

    def weighted(errors):
        return (errors * weights).sum() / weights.sum().clamp_min(1)

    teacher = weighted(distance(label))
    retention = weighted(distance(original))
    return teacher + cfg.anchor * retention, teacher, retention


class Plasticity:
    """Train the selected vectors, leaving even the output biases and scales untouched."""

    def __init__(self, circuit, cfg: Fit):
        check_anatomy(circuit.policy, circuit.structural_control)
        self.p = p = circuit.policy.requires_grad_(False)
        self.cfg = cfg
        self.frozen = frozen_fingerprint(p)
        self.device = p.log_std.device
        self.generator = torch.Generator(device=self.device).manual_seed(cfg.seed)
        self.params = {name: param for name, param in p.named_parameters() if name in PLASTIC}
        if set(self.params) != set(PLASTIC):
            raise ValueError("missing parameters")
        self.origin = {k: x.detach().clone() for k, x in self.params.items()}
        generic = 0.0 if cfg.coordinates == "tau" else 1.0
        factors = dict(zip(PLASTIC, (generic, cfg.chemical_factor, cfg.tau_factor), strict=True))
        groups = []
        for k in PLASTIC:
            if factors[k]:
                groups.append(
                    dict(params=[self.params[k].requires_grad_()], lr=cfg.lr * factors[k])
                )
        self.optimizer = torch.optim.Adam(groups)
        self.budget = SynapticBudget(p.core, cfg.row_cap) if cfg.row_cap else None
        self.step = 0
        self.radii = dict(
            zip(PLASTIC, (cfg.max_delta, cfg.chemical_radius, cfg.tau_radius), strict=True)
        )
        if cfg.tau_factor and (p.core.tau_theta - cfg.tau_radius > _tau_ceiling(p.core)).any():
            raise ValueError("tau radius does not intersect the trainable range")

    def update(self, data, labels, weights, *, indices=None):
        """Eq. 11. Labels, safety cases and paired errors exist only on the training side."""
        cfg = self.cfg
        idx = indices
        if idx is None:
            idx = torch.randint(
                len(labels), (cfg.batch,), generator=self.generator, device=self.device
            )
        elif idx.shape != (cfg.batch,) or idx.dtype != torch.long:
            raise ValueError("invalid planned training batch")
        self.optimizer.zero_grad(set_to_none=True)
        batch = {k: v[idx] for k, v in data.items() if k not in {"kinematics", "hits"}}
        latent, activity, pair, mask = replay(
            self.p, batch, cfg.burn, paired=bool(cfg.pair_weight), delay=cfg.delay
        )
        live = batch["live"][:, cfg.burn :]
        truth = latents(labels[idx, cfg.burn :], self.p.contract)
        nll = imitation_nll(
            latent, truth, self.p.log_std, cfg.turn_scale, self.p.config.log_std_init
        )
        count = live.sum().clamp_min(1)
        teacher = torch.where(live, nll, 0.0).sum() / count
        supervised = teacher
        if cfg.visible_huber:
            robust = imitation_nll(
                latent,
                truth,
                self.p.log_std,
                cfg.turn_scale,
                self.p.config.log_std_init,
                robust_mask=live & ~batch["occluded"][:, cfg.burn :],
            )
            supervised = torch.where(live, robust, 0.0).sum() / count
        penalty = cfg.activity * torch.where(live, activity, 0.0).sum() / count
        retention = latent.new_zeros(())
        if cfg.visible_kl:
            retention = visible_kl(
                latent,
                batch["reference"][:, cfg.burn :],
                self.p.log_std,
                live,
                batch["occluded"][:, cfg.burn :],
            )
        loss = supervised + penalty + cfg.pair_weight * pair + cfg.visible_kl * retention
        loss.backward()
        core = self.p.core
        # Per-path chemical offsets and generic gains would otherwise duplicate the same DOF.
        if core.gain_theta.requires_grad:
            core.gain_theta.grad.index_fill_(0, core.plastic_index, 0.0)
        norms = [
            torch.linalg.vector_norm(t.grad) if t.grad is not None else loss.new_zeros(())
            for t in (self.params[k] for k in PLASTIC)
        ]
        norm = nn.utils.clip_grad_norm_(
            list(self.params.values()), max_norm=1.0, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.project()
        self.step += 1
        return torch.stack(
            (
                loss.detach(),
                teacher.detach(),
                penalty.detach(),
                norm,
                *norms,
                pair.detach(),
                mask.sum().float(),
                retention.detach(),
                supervised.detach(),
            )
        )

    @torch.no_grad()
    def project(self):
        """Same physiological restrictions after each DAgger or PPO optimizer step."""
        for k, x in self.params.items():
            x.clamp_(self.origin[k] - self.radii[k], self.origin[k] + self.radii[k])
        if self.cfg.tau_factor:
            self.p.core.tau_theta.clamp_max_(_tau_ceiling(self.p.core))
        if self.cfg.chemical_factor:
            self.p.core.project_plastic_()
        if self.budget:
            self.budget.project(self.p.core)

    @torch.no_grad()
    def audit(self):
        if frozen_fingerprint(self.p) != self.frozen:
            raise ValueError("frozen parameter changed")
        core = self.p.core
        idx = core.plastic_index
        if self.cfg.coordinates == "tau" and any(
            x.grad is not None or x.requires_grad or not torch.equal(x, self.origin[k])
            for k, x in self.params.items()
            if k != PLASTIC[2]
        ):
            raise ValueError("time-constant study altered another parameter")
        if not torch.equal(core.gain_theta[idx], self.origin[PLASTIC[0]][idx]):
            raise ValueError("chemical gain updated twice")
        for name, param in self.p.named_parameters():
            if name not in PLASTIC and (param.grad is not None or param.requires_grad):
                raise ValueError("gradient outside the circuit")
        tau = core.time_constants()
        g = core.gains()
        if self.budget:
            self.budget.verify(core)
        certificate = stability(core)
        if (
            not torch.isfinite(g).all()
            or (g <= 0).any()
            or not torch.isfinite(tau).all()
            or (tau < 0.01).any()
            or (tau > 10).any()
            or (g[idx] < core.plastic_lo).any()
            or (g[idx] > core.plastic_hi).any()
            or not torch.equal(core.weight_values().sign(), core.signed_fraction.sign())
        ):
            raise ValueError("physiological constraint failed")
        deltas = {}
        for k, x in changes(self.p).items():
            delta = (x - self.origin[k].cpu()).abs()
            if float(delta.max()) > self.radii[k] + 2e-5:
                raise ValueError("update radius exceeded")
            deltas[k] = dict(changed=int(delta.count_nonzero()), max_abs=float(delta.max()))
        return dict(
            step=self.step,
            frozen=self.frozen,
            updates=deltas,
            nodes=self.p.graph.n_nodes,
            edges=self.p.graph.n_edges,
            signed_graph_unchanged=True,
            recurrent=certificate,
            tau_s=[float(tau.min()), float(tau.max())],
            gain=[float(g.min()), float(g.max())],
            effective_coordinates=sum(p.numel() for p in self.params.values() if p.requires_grad)
            - (idx.numel() if core.gain_theta.requires_grad else 0),
        )


def _tau_ceiling(core):
    """Stay just inside the forward clamp, including softplus rounding."""
    span = core.config.tau_max_s - core.config.tau_min_s
    hi = span + math.log(-math.expm1(-span))
    return hi - 2 * torch.finfo(core.tau_theta.dtype).eps * (abs(hi) + 1)
