"""Bounded training cost for fast losses of range or bearing margin.

Inspired by Zeng, Zhang & Sreenath (ACC 2021), Eq. 6. This is a soft penalty
on realized transitions. No action filter, privileged action label or safety
guarantee is implied. Only the scalar training reward changes.
"""

import math
from dataclasses import replace

import torch
from flytrack_v2.contracts import SUCCESS_RULE
from flytrack_v2.train.ppo import CRITIC_FEATURES

DT = 0.05
HORIZON = 1.0
CONTACT = 0.33
FOLLOWING = 1.0
MAX_COST = 0.15
SCALES = (0.1, 0.1, 0.5)
FIELDS = frozenset(
    {
        "barrier_cost_mean",
        "barrier_cost_peak",
        "barrier_reward",
        "barrier_eligible",
        "barrier_active",
        "barrier_near",
        "barrier_far",
        "barrier_angle",
    }
)


def recipe():
    return dict(
        name="occlusion-margin-v1",
        version=1,
        dt_s=DT,
        horizon_s=HORIZON,
        contact_m=CONTACT,
        tracking_m=SUCCESS_RULE.distance_m,
        bearing_deg=SUCCESS_RULE.bearing_deg,
        scales=list(SCALES),
        saturation="sum-positive-over-one-plus-sum-positive",
        maximum=MAX_COST,
        survival_center_m=FOLLOWING,
        survival_width_m=3.0,
        groups=[1, 2, 3],
        terminal="exclude-natural-use-forced-final",
    )


def _margins(features, half):
    distance = features[..., 2] * half
    bearing = torch.atan2(features[..., 4], features[..., 3]).abs()
    h = torch.stack(
        (
            distance - CONTACT,
            SUCCESS_RULE.distance_m - distance,
            math.radians(SUCCESS_RULE.bearing_deg) - bearing,
        ),
        dim=-1,
    )
    return h, distance


def _endpoints(rollout, steps, rows, seconds):
    """Use the same before-reset endpoints as the frozen GAE implementation."""
    shape = (steps, rows)
    r, f, last = rollout.reward, rollout.features, rollout.last_features
    final, natural, forced = rollout.final_features, rollout.terminated, rollout.truncated
    groups = rollout.speed_group
    if (
        groups is None
        or r.shape != shape
        or f.shape != (*shape, CRITIC_FEATURES)
        or last.shape != (rows, CRITIC_FEATURES)
        or final.shape != f.shape
        or any(x.shape != shape for x in (natural, forced, groups))
        or any(x.dtype != torch.bool for x in (natural, forced))
        or groups.dtype != torch.uint8
        or any(x.dtype != torch.float32 for x in (r, f, last, final))
        or any(
            x.device != r.device or x.requires_grad
            for x in (r, f, last, final, natural, forced, groups)
        )
    ):
        raise ValueError("malformed training transition batch")

    # The next ordinary observation after a reset belongs to a different episode.
    # Forced first-episode cuts bootstrap at final_features. Natural endings (both
    # collision and time limit) are ineligible and have no saved final_features.
    sequence = torch.cat((f, last[None]))
    after = torch.where(forced[..., None], final, sequence[1:])
    after = torch.where(natural[..., None], f, after)
    selected = (groups >= 1) & (groups <= 3)
    hidden = f[..., 16]
    elapsed = (after[..., 23] - f[..., 23]) * seconds
    unit = after[..., 3].square() + after[..., 4].square()
    start_unit = f[..., 3].square() + f[..., 4].square()
    valid = (
        torch.isfinite(sequence).all()
        & torch.isfinite(final).all()
        & torch.isfinite(r).all()
        & (groups <= 4).all()
        & (~(natural & forced)).all()
        & ((hidden == 0) | (hidden == 1)).all()
        & (~selected | (hidden == 1)).all()
        & ((groups != 4) | (hidden == 0)).all()
        & (natural | ((elapsed - DT).abs() < 2e-5)).all()
        & ((unit - 1).abs() < 2e-5).all()
        & ((start_unit - 1).abs() < 2e-5).all()
        & (f[..., 2] >= 0).all()
        & (after[..., 2] >= 0).all()
    )
    if not valid:
        raise ValueError("invalid, nonfinite or misaligned barrier transitions")
    return f, after, selected & ~natural


@torch.no_grad()
def collect(collector, steps, *, kickstart):
    """Collect the unmodified rollout once, then reduce margins to a detached cost."""
    worlds = collector.worlds
    xmin, ymin, xmax, ymax = collector.walls
    half = 0.5 * max(xmax - xmin, ymax - ymin)
    seconds = collector.episode_seconds
    if (
        len(worlds) != 4
        or not all(math.isfinite(x) for x in collector.walls)
        or xmax <= xmin
        or ymax <= ymin
        or type(steps) is not int
        or steps < 1
        or not math.isfinite(seconds)
        or seconds <= 0
        or any(
            w.reward_kind != "track_v2"
            or not math.isclose(w.contract.control_dt, DT)
            or not math.isclose(w.agent_radius + w.target_radius, CONTACT)
            or not math.isclose(w.following, FOLLOWING)
            or tuple(w.walls) != tuple(collector.walls)
            or not math.isclose(w.episode_seconds, seconds)
            or w.num_envs != worlds[0].num_envs
            or w.num_envs < 1
            for w in worlds
        )
    ):
        raise ValueError("incompatible barrier worlds")

    batch, stats = collector.collect_ppo(steps, kickstart=kickstart)
    before, after, eligible = _endpoints(batch, steps, 4 * worlds[0].num_envs, seconds)
    h, _ = _margins(before, half)
    next_h, distance = _margins(after, half)
    # The positive part is zero iff h(t+1) >= (1 - DT/HORIZON) h(t).
    deficit = ((h - next_h) * (HORIZON / DT) - h).relu() / h.new_tensor(SCALES)
    # track_v2_reward grants 0.9*b outside collisions. Never spend more than
    # one sixth of that part. In particular, no recurring debt beyond 4 m.
    b = (1 - (distance - FOLLOWING).abs() / 3).clamp_min(0)
    deficit = deficit.masked_fill(~(eligible & (b > 0))[..., None], 0)
    total = deficit.sum(-1)
    cost = MAX_COST * b * (total / (1 + total))
    if not torch.isfinite(cost).all():
        raise ValueError("nonfinite barrier cost")
    reward = batch.reward - cost
    near, far, angle = (deficit > 0).float().mean(dim=(0, 1)).unbind()
    return replace(batch, reward=reward), dict(
        stats,
        barrier_cost_mean=cost.mean(),
        barrier_cost_peak=cost.max(),
        barrier_reward=reward.mean(),
        barrier_eligible=eligible.float().mean(),
        barrier_active=(total > 0).float().mean(),
        barrier_near=near,
        barrier_far=far,
        barrier_angle=angle,
    )


def check_metrics(row, enabled):
    """Validate every update, including critic-only warmup and restored histories."""
    keys = {k for k in row if k.startswith("barrier_")}
    if keys != (FIELDS if enabled else set()):
        raise ValueError("missing or unexpected barrier metrics")
    if not enabled:
        return
    if not all(
        type(row.get(k)) in (int, float) and math.isfinite(row[k])
        for k in (*FIELDS, "reward_per_step")
    ):
        raise ValueError("invalid barrier history")
    mean, peak = row["barrier_cost_mean"], row["barrier_cost_peak"]
    active, eligible = row["barrier_active"], row["barrier_eligible"]
    near, far, angle = row["barrier_near"], row["barrier_far"], row["barrier_angle"]
    # Near and far deficits are mutually exclusive. Bearing may coincide with either.
    eps = 1e-6
    if (
        not 0 <= mean <= peak + eps
        or not 0 <= peak <= MAX_COST + eps
        or not 0 <= active <= eligible <= 1
        or not 0 <= min(near, far, angle)
        or max(near + far, angle) > active + eps
        or active > near + far + angle + eps
        or mean > peak * active + eps
        or (active > 0) != (peak > 0)
        or (active > 0) != (mean > 0)
        or not math.isclose(
            row["reward_per_step"] - mean, row["barrier_reward"], rel_tol=0, abs_tol=2e-5
        )
    ):
        raise ValueError("inconsistent barrier history")
