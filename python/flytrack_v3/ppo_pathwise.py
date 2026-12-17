"""Training-only local trajectory cost for a replayed deterministic DN command sequence.

This is a short open-loop surrogate: target motion is independent of the agent, but
observations are held at the sampled values. It is not a gradient through the sensors,
an action demonstration, or a replacement for PPO's real contact and success outcomes.
"""

import math
from dataclasses import dataclass

import torch
from flytrack_v2.contracts import SUCCESS_RULE
from flytrack_v2.train.config import SCENARIO_NAMES
from flytrack_v2.train.ppo import CRITIC_FEATURES
from torch import Tensor

STEPS, WINDOW = 32, 16
DT, SECONDS = 0.05, 60.0
V_MAX, W_MAX = 0.5, 1.5
ACCEL = (1.0, 3.0)
AGENT, CONTACT = 0.18, 0.33
GUARD = 0.0004
NEAR, FAR, ANGLE, CLEARANCE = 0.67, 1.55, 25.0, 0.20
COS_SAFE = math.cos(math.radians(ANGLE))
COS_LIMIT = math.cos(math.radians(SUCCESS_RULE.bearing_deg))
WEIGHTS = (2.0, 1.0, 1.0, 2.0)
NORMALIZER = max(WEIGHTS[:2]) + sum(WEIGHTS[2:])  # near and far are disjoint
COUNTS = ("eligible", "active", "segment_starts", "first_contact", "stopped_after")


def recipe():
    """Training identity. The outer loss multiplier is set by the caller."""
    return dict(
        name="fixed-observation-unicycle-v1",
        steps=STEPS,
        window=WINDOW,
        dt_s=DT,
        episode_seconds=SECONDS,
        speed_max_m_s=V_MAX,
        turn_max_rad_s=W_MAX,
        linear_accel_m_s2=ACCEL[0],
        angular_accel_rad_s2=ACCEL[1],
        agent_radius_m=AGENT,
        contact_m=CONTACT,
        sweep_guard_m=GUARD,
        sweep="relative-chord-minimum-and-wall-endpoints",
        distance_band_m=[NEAR, FAR],
        tracking_m=SUCCESS_RULE.distance_m,
        angle_band_deg=ANGLE,
        tracking_deg=SUCCESS_RULE.bearing_deg,
        wall_clearance_m=CLEARANCE,
        groups=[1, 2, 3],
        inclusion="occluded-live-no-done-any-valid-sensor",
        penalty="positive-square-over-one-plus-positive-square",
        weights=dict(zip(("near", "far", "heading", "wall"), WEIGHTS, strict=True)),
        normalizer=NORMALIZER,
        hit="half-plus-half-cost-then-one-until-segment-end",
        reduction="mean-over-original-eligible-steps",
    )


@dataclass(frozen=True)
class _Geometry:
    # Environment-major, two independent windows. No tensor is part of a policy state.
    trace: Tensor
    eligible: Tensor
    starts: Tensor
    integrate: Tensor
    limits: Tensor
    walls: Tensor


def _blocks(x):
    return x.transpose(0, 1).unflatten(1, (STEPS // WINDOW, WINDOW))


@torch.no_grad()
def prepare(rollout, tags, walls):
    """Decode the detached PPO critic record once, before shuffling environment columns."""
    f, last, code = rollout.features, rollout.last_features, rollout.code
    end, cut, group = rollout.terminated, rollout.truncated, rollout.speed_group
    if f.ndim != 3 or f.shape[0] != STEPS or f.shape[2] != CRITIC_FEATURES:
        raise ValueError("expected 32 steps of the 24-column critic")
    n = f.size(1)
    if (
        not n
        or group is None
        or last.shape != (n, CRITIC_FEATURES)
        or code.shape != (STEPS, n, 298)
        or tags.shape != (n, 3)
        or tags.requires_grad
        or any(t.shape != (STEPS, n) for t in (end, cut, group))
        or any(t.dtype != torch.bool for t in (end, cut))
        or group.dtype != torch.uint8
        or f.dtype not in (torch.float32, torch.float64)
        or last.dtype != f.dtype
        or code.dtype != f.dtype
        or any(t.device != f.device or t.requires_grad for t in (f, last, code, end, cut, group))
    ):
        raise ValueError("invalid or attached rollout for pathwise cost")
    xmin, ymin, xmax, ymax = walls
    if not all(map(math.isfinite, walls)) or xmax <= xmin or ymax <= ymin:
        raise ValueError("invalid arena")
    half = 0.5 * max(xmax - xmin, ymax - ymin)
    bounds = f.new_tensor([[xmin, ymin], [xmax, ymax]])
    limits = f.new_tensor([[0.0, -W_MAX], [V_MAX, W_MAX], list(ACCEL)], dtype=torch.float64)

    # See flytrack_v2.train.ppo.critic_features. f[...,0:2] is egocentric,
    # while f[...,9] and f[...,11] are distances from the west and south walls.
    all_f = torch.cat((f, last[None]))
    c, s = all_f[..., 14], all_f[..., 15]
    pos = bounds[0] + half * torch.stack((all_f[..., 9], all_f[..., 11]), -1)
    x, y = all_f[..., 0], all_f[..., 1]
    target = pos + half * torch.stack((x * c - y * s, x * s + y * c), -1)
    previous = torch.stack((f[..., 7] * V_MAX, f[..., 8]), -1)
    selected = (group >= 1) & (group <= 3)
    flags = code[..., -4:]
    eligible = selected & ~(end | cut) & (flags > 0.5).any(-1)
    elapsed = (all_f[1:, :, 23] - all_f[:-1, :, 23]) * SECONDS
    occlusion = tags[:, 2].to(f.device) == SCENARIO_NAMES.index("occlusion")
    # One host check per rollout. A reset row's next features belong to *another*
    # episode, including natural time limits. Neither kind of done supplies an endpoint.
    ok = (
        torch.isfinite(all_f).all()
        & ((flags == 0) | (flags == 1)).all()
        & (group <= 4).all()
        & (~(end & cut)).all()
        & (~selected | (occlusion & (f[..., 16] == 1))).all()
        & (~eligible | ((elapsed - DT).abs() <= 2e-5)).all()
        & ((c.square() + s.square() - 1).abs() <= 2e-5).all()
        & ((f[..., 7] >= 0) & (f[..., 7] <= 1) & (f[..., 8].abs() <= W_MAX)).all()
    )
    if not ok:
        raise ValueError("nonfinite, misaligned or invalid trajectory geometry")
    # Every segment starts at the actual pre-action pose and applied velocity.
    # The triangular mask keeps all future integrations strictly inside a segment.
    valid = _blocks(eligible)
    restart = ~valid | ~torch.nn.functional.pad(valid[..., :-1], (1, 0), value=False)
    t = torch.arange(WINDOW, device=f.device)
    origin = (restart.long() * t).cummax(-1).values
    integrate = (t >= origin[..., None]) & (t <= t[:, None])
    pose = _blocks(torch.cat((pos[:-1], torch.atan2(s[:-1], c[:-1])[..., None]), -1))
    start = pose.gather(2, origin[..., None].expand_as(pose))
    post = torch.where(eligible[..., None], target[1:], target[:-1])
    trace = torch.cat((start, _blocks(previous), _blocks(target[:-1]), _blocks(post)), -1)
    return _Geometry(trace, valid, valid & restart, integrate.to(f), limits, bounds)


def _apply(commands, previous, starts, limits):
    """Use the physical actuator envelope, including slew from counterfactual commands."""
    lo, hi, accel = limits.unbind(0)
    delta = accel * DT
    # The world forms the bounds in float64 and stores each applied command in float32.
    requests = commands.clamp(lo.to(commands), hi.to(commands)).double().unbind(1)
    observed, starts = previous.unbind(1), starts.unsqueeze(-1).unbind(1)
    value = observed[0]
    applied = []
    for request, prior, first in zip(requests, observed, starts, strict=True):
        base = torch.where(first, prior, value).double()
        value = request.clamp(base - delta, base + delta).to(commands.dtype)
        applied.append(value)
    return torch.stack(applied, 1)


def _motion(start, applied, integrate):
    """Exact constant-twist arcs up to the small-angle sinc expansion."""
    turn = DT * applied[..., 1]
    yaw = start[..., 2] + torch.bmm(integrate, turn.unsqueeze(-1)).squeeze(-1)
    mid = yaw - 0.5 * turn
    # sin(turn/2)/(turn/2) for |turn| <= 0.075. Error < 6e-13, finite derivative at 0.
    sq = turn.square()
    travel = DT * applied[..., 0] * (1 - sq * (1 / 24 - sq / 1920))
    step = travel[..., None] * torch.stack((mid.cos(), mid.sin()), -1)
    pos = start[..., :2] + torch.bmm(integrate, step)
    return pos, yaw, step


@torch.no_grad()
def _contact(pos, step, before, after, walls):
    """Conservative swept test for the surrogate only. The real simulator is unchanged.

    The 50 ms agent arc deviates from its chord by at most v_max*w_max*dt²/8
    (0.235 mm). The 0.20 m/s target turns at most 0.4 rad/s (0.025 mm more).
    The additional guard includes rounding. Endpoint-only checks miss grazing paths.
    """
    initial = pos - step
    rel = before - initial
    delta = after - pos - rel
    u = -(rel * delta).sum(-1) / delta.square().sum(-1).clamp_min(1e-12)
    closest = rel + u.clamp(0, 1)[..., None] * delta
    touch = closest.square().sum(-1) <= (CONTACT + GUARD) ** 2
    bottom = torch.minimum(initial, pos) - walls[0]
    top = walls[1] - torch.maximum(initial, pos)
    return touch | (torch.minimum(bottom, top).amin(-1) <= AGENT + GUARD)


def _cost(pos, yaw, target, walls):
    """Bounded smooth positive-part penalties, with no angular branch cut."""
    r = target - pos
    distance = r.norm(dim=-1)
    cosine = (r[..., 0] * yaw.cos() + r[..., 1] * yaw.sin()) / distance.clamp_min(CONTACT)
    margin = torch.minimum(pos - walls[0], walls[1] - pos).amin(-1) - AGENT
    z = torch.stack(
        (
            (NEAR - distance) / (NEAR - CONTACT),
            (distance - FAR) / (SUCCESS_RULE.distance_m - FAR),
            (COS_SAFE - cosine) / (COS_SAFE - COS_LIMIT),
            (CLEARANCE - margin) / CLEARANCE,
        ),
        -1,
    )
    # rho is in [0,1); its maximum absolute slope is 9/(8 sqrt(3)).
    sq = z.relu().square()
    near, far, head, wall = (sq / (1 + sq)).unbind(-1)
    a, b, c, d = WEIGHTS
    return (a * near + b * far + c * head + d * wall) / NORMALIZER


def loss(mode, data, index):
    """Return the mean trajectory cost and int64 counts in COUNTS order.

    Only the recurrent actor's deterministic output carries gradients. All rows
    in both windows run in parallel. No scalar readbacks occur in a minibatch.
    """
    if (
        index.ndim != 1
        or not index.numel()
        or index.dtype != torch.long
        or mode.shape != (STEPS, index.numel(), 2)
        or mode.device != data.trace.device
        or index.device != mode.device
        or mode.dtype != data.trace.dtype
    ):
        raise ValueError("expected [32,B,2] commands and B environment indices")

    def take(x):
        return x.index_select(0, index).flatten(0, 1)

    trace, valid, starts = take(data.trace), take(data.eligible), take(data.starts)
    integrate = take(data.integrate)
    origin, previous, before, after = trace.split((3, 2, 2, 2), -1)
    applied = _apply(_blocks(mode).flatten(0, 1), previous, starts, data.limits)
    pos, yaw, step = _motion(origin, applied, integrate)
    hit = _contact(pos, step, before, after, data.walls) & valid
    # Once contact occurs, all following original opportunities in the same
    # segment cost one, without gradient. Early collision cannot save any costs.
    hits = torch.bmm(integrate, hit.unsqueeze(-1).to(mode)).squeeze(-1)
    stopped = hits > hit.to(mode)
    active = valid & ~stopped
    first = active & hit
    cost = _cost(pos, yaw, after, data.walls)
    cost = torch.where(first, 0.5 + 0.5 * cost, cost)
    cost = torch.where(stopped, 1.0, cost).masked_fill(~valid, 0)
    counts = torch.stack((valid, active, starts, first, stopped)).sum((1, 2))
    return cost.sum() / counts[0].clamp_min(1), counts
