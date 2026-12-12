"""Training constraints and independent checks for the recurrent neural dynamics.

For positive d and q = max_i (|W| d)_i / d_i, the fixed-input update is
Lipschitz with bound max_i a_i + (1-a_i) (|W|d)_i / d_i, where a_i is the
membrane decay. This uses the 1-Lipschitz property of the ideal softplus.
q >= 1 is inconclusive. A stable bound alone says nothing about tracking.
"""

from __future__ import annotations

import numpy as np
import torch
from flytrack_v2.model.core import inverse_softplus

from .circuit import changes, fingerprint, frozen_fingerprint


def diagonal(rows, columns, weights, nodes, iterations=200):
    """Construct a strictly positive comparison vector, then check the actual inequalities."""
    rows = np.asarray(rows, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    absolute = np.abs(np.asarray(weights, dtype=np.float64))
    if (
        nodes < 1
        or iterations < 1
        or rows.ndim != 1
        or rows.shape != columns.shape
        or rows.shape != absolute.shape
        or (rows < 0).any()
        or (columns < 0).any()
        or (rows >= nodes).any()
        or (columns >= nodes).any()
        or not np.isfinite(absolute).all()
    ):
        raise ValueError("expected a finite square matrix")

    def recurrent(x):
        return np.bincount(rows, weights=absolute * x[columns], minlength=nodes)

    d = np.ones(nodes)
    for _ in range(iterations):
        d = 1 + recurrent(d) / 0.97
        d /= max(1.0, d.max() / 1e4)
    if not np.isfinite(d).all() or d.min() <= 0:
        raise ValueError("invalid comparison vector")
    return d, recurrent(d) / d


def comparison(core):
    csr = core.csr
    return diagonal(
        csr.rows.cpu().numpy(),
        csr.columns.cpu().numpy(),
        core.weight_values().detach().cpu().numpy(),
        core.n_nodes,
    )


@torch.no_grad()
def stability(core):
    d, ratio = comparison(core)
    tau = core.time_constants()[core.node_type].double().cpu().numpy()
    decay = np.exp(-core.neural_dt / tau)
    bound = float((decay + (1.0 - decay) * ratio).max())
    return dict(
        certified=bool(ratio.max() < 1 - 1e-6 and bound < 1),
        absolute_ratio=float(ratio.max()),
        max_substep_bound=bound,
        max_step_bound=bound**core.substeps,
        comparison_range=[float(d.min()), float(d.max())],
    )


def scales(base, proposal, labels, rows, cost, capacities):
    """Limit only positive increases, preserving all labels shared by multiple recipients."""
    excess = (proposal - base).clamp_min(0)
    retained = torch.minimum(proposal, base)
    load = torch.zeros_like(capacities).scatter_add_(0, rows, cost * retained[labels])
    extra = torch.zeros_like(capacities).scatter_add_(0, rows, cost * excess[labels])
    row_scale = ((capacities - load) / extra.clamp_min(1e-12)).clamp(0, 1)
    return torch.ones_like(base).scatter_reduce_(0, labels, row_scale[rows], reduce="amin")


class SynapticBudget:
    """Project candidate changes during training only. No operation is added to inference."""

    @torch.no_grad()
    def __init__(self, core, limit):
        d, ratio = comparison(core)
        if (
            core.config.gain_parameterization != "softplus"
            or not 0.97 <= limit < 1
            or ratio.max() >= limit - 1e-5
        ):
            raise ValueError("initial gains exceed the prescribed comparison bound")
        device = core.gain_theta.device
        self.base = core.gains().clone()
        self.labels = core.edge_label.long()
        self.rows = core.csr.rows.long()
        w = torch.as_tensor(d, device=device, dtype=self.base.dtype)
        self.cost = core.signed_fraction.to(w).abs() * w[core.csr.columns.long()] / w[self.rows]
        self.cap = torch.full_like(w, limit - 1e-5)

    @torch.no_grad()
    def project(self, core):
        proposed = core.gains()
        scale = scales(self.base, proposed, self.labels, self.rows, self.cost, self.cap)
        adjust = (scale < 1.0) & (proposed > self.base)
        constrained = torch.lerp(self.base, proposed, scale)
        theta = inverse_softplus(constrained)
        idx = core.plastic_index
        old = core.gain_theta
        core.gain_delta.copy_(torch.where(adjust[idx], theta[idx] - old[idx], core.gain_delta))
        adjust.index_fill_(0, idx, False)
        old.copy_(torch.where(adjust, theta, old))
        core.project_plastic_()

    @torch.no_grad()
    def verify(self, core):
        x = self.cost * core.gains()[self.labels]
        actual = torch.zeros_like(self.cap).scatter_add_(0, self.rows, x)
        if not (actual <= self.cap + 9e-6).all():
            raise ValueError("synaptic budget exceeded")
        return float(actual.max())


# Development screens in model units, unrelated to field measurements.
NEUTRAL_PEAK = 10.0
NEUTRAL_DRIFT = 0.01


def neutral_passes(blocks):
    """Signed nonlinear test. The sufficient bound is deliberately not an admission rule."""
    return (
        [x["end_s"] for x in blocks] == list(range(8, 65, 8))
        and all(x["finite"] and 0 <= x["max_abs"] <= NEUTRAL_PEAK for x in blocks)
        and 0 <= blocks[-1]["drift"] <= NEUTRAL_DRIFT
    )


@torch.no_grad()
def quiet(circuit):
    p = circuit.policy
    before = frozen_fingerprint(p), fingerprint(changes(p))
    guard = stability(p.core)
    voltage = p._bias_state(1, p.log_std.device)
    blank = p.input_norm.neutral_code()
    blocks = []
    ok = True
    for end in range(8, 65, 8):
        start = voltage
        peak = []
        for _ in range(160):
            voltage = p.forward_code(blank, voltage).central_state
            peak.append(voltage.abs().max())
        max_abs = torch.stack(peak).max()
        ok = bool(max_abs.isfinite())
        blocks.append(
            dict(
                end_s=end,
                finite=ok,
                max_abs=float(max_abs) if ok else None,
                drift=float((voltage - start).abs().max()) if ok else None,
            )
        )
        if not ok:
            break
    if before != (frozen_fingerprint(p), fingerprint(changes(p))):
        raise ValueError("neutral replay changed weights")
    return dict(
        frozen=before[0],
        dynamics=before[1],
        recurrent=guard,
        neutral=blocks,
        finite_64s=ok,
        eligible=neutral_passes(blocks),
        limits=dict(peak=NEUTRAL_PEAK, final_drift=NEUTRAL_DRIFT),
    )
