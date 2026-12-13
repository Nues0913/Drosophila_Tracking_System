"""Training-only approach penalty. The actor never receives a cost or a distance."""

from __future__ import annotations

import math
from dataclasses import replace

import torch


def approach_spec():
    return dict(name="inward-target-v1", contact_m=0.33, following_m=1.0, scale=10.0)


@torch.no_grad()
def approach_cost(start, end):
    """Charge an increase in proximity risk, without paying for retreat."""
    if (
        start.shape != end.shape
        or start.ndim != 2
        or not start.numel()
        or start.device != end.device
        or start.dtype != end.dtype
        or not start.is_floating_point()
        or not ((start >= 0) & (end >= 0) & start.isfinite() & end.isfinite()).all()
    ):
        raise ValueError("invalid pre-reset distances")
    spec = approach_spec()

    def risk(d):
        gap = spec["following_m"] - spec["contact_m"]
        frac = ((spec["following_m"] - d) / gap).clamp(0, 1)
        # The float32 subtraction at exactly 0.33 m can round below the
        # separately rounded width of the band. Contact is the full endpoint.
        return torch.where(d <= spec["contact_m"], 1.0, frac.square())

    return spec["scale"] * (risk(end) - risk(start)).clamp_min(0)


class _DistanceRecorder:
    """Capture the actual end of each transition, including auto-reset steps."""

    def __init__(self, world):
        self.world = world
        self.ends = []

    def __getattr__(self, name):
        return getattr(self.world, name)

    def step(self, action):
        result = self.world.step(action)
        # Captured CUDA graphs can reuse the same info buffer on the next step.
        self.ends.append(result.info["distance_m"].detach().clone())
        return result


@torch.no_grad()
def collect_with_cost(collector, steps, *, kickstart):
    """Leave sensors, trajectories, base episode statistics and resets unchanged."""
    spec = approach_spec()
    worlds = collector.worlds
    xmin, ymin, xmax, ymax = collector.walls
    half = 0.5 * max(xmax - xmin, ymax - ymin)
    if (
        len(worlds) != 4
        or half <= 0
        or any(
            not math.isclose(w.agent_radius + w.target_radius, spec["contact_m"])
            or not math.isclose(w.following, spec["following_m"])
            or tuple(w.walls) != tuple(collector.walls)
            for w in worlds
        )
    ):
        raise ValueError("incompatible geometry for approach cost")
    taps = [_DistanceRecorder(w) for w in worlds]
    collector.worlds = taps
    try:
        rollout, metrics = collector.collect_ppo(steps, kickstart=kickstart)
    finally:
        collector.worlds = worlds
    if any(len(t.ends) != steps for t in taps) or rollout.features.shape != (
        *rollout.reward.shape,
        24,
    ):
        raise ValueError("missing world steps or critic features")
    # Column 2 of the original critic is the pre-action distance divided by half.
    start = rollout.features[..., 2] * half
    end = torch.cat([torch.stack(t.ends) for t in taps], dim=1).to(start)
    continuous = ~(rollout.terminated[:-1] | rollout.truncated[:-1])
    if not torch.allclose(end[:-1][continuous], start[1:][continuous], atol=2e-6, rtol=2e-6):
        raise ValueError("misaligned critic distances and world transitions")
    cost = approach_cost(start, end)
    reward = rollout.reward - cost
    return replace(rollout, reward=reward), dict(
        metrics,
        approach_cost_mean=cost.mean(),
        approach_cost_peak=cost.amax(),
        approach_share=(cost > 0).float().mean(),
        optimized_reward_per_step=reward.mean(),
    )
