"""Wave 2 training losses and schedules. No state, policy or deployment entry point."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from . import ppo_wave

REGISTRATION = "46e830f"
HOLDOUT = 89600
ARMS = ("conflict", "bias", "speed_contrast", "kl60")
ALGORITHM = "circuit-wave2-development"
BIAS = "core.bias"
BIAS_SHAPE = (1847,)
BIAS_RATE = 0.1
BIAS_RADIUS = 0.01
WIDTH = 5
MIN_SPREAD = 0.02
TARGET = 0.04
SCALE = 0.05
CONTRAST_COEF = 0.10
TURN_MULTIPLIER = 2.0
WORLDS_MOTIONS = 4
START = ppo_wave.START
DYNAMICS = ppo_wave.DYNAMICS
GATE = ppo_wave.GATE


def recipe(arm):
    if arm not in ARMS:
        raise ValueError("unknown Wave 2 treatment")
    spec = dict(arm=arm, registration=REGISTRATION, start=START, checkpoint_units=96)
    if arm == "conflict":
        spec.update(multiplier=TURN_MULTIPLIER, resolution=ppo_wave.RESOLUTION, reacquire_steps=1)
    if arm == "bias":
        spec.update(parameter=BIAS, length=BIAS_SHAPE[0], rate=BIAS_RATE, radius=BIAS_RADIUS)
    if arm == "speed_contrast":
        spec.update(
            window=WIDTH,
            min_spread=MIN_SPREAD,
            target=TARGET,
            scale=SCALE,
            weight=CONTRAST_COEF,
            tails=0.25,
            strata="world-motion",
        )
    if arm == "kl60":
        spec["fraction"] = 0.60
    return spec


def configure(base, arm):
    if (
        base["rows"],
        base["rollout_steps"],
        base["updates"],
        base["minibatches"],
        base["micro_batch"],
        base["epochs"],
        base["kickstart"]["anneal_fraction"],
    ) != (1024, 32, 306, 8, 128, 4, 0.30):
        raise ValueError("unmatched Wave 2 budget")
    cfg = dict(base, wave2=recipe(arm), occlusion_speed=dict(base["occlusion_speed"], coef=0.10))
    if arm == "kl60":
        cfg["kickstart"] = dict(base["kickstart"], anneal_fraction=0.60)
    return cfg


def _check(code, group, end):
    if (
        group.ndim != 2
        or code.shape != (*group.shape, 298)
        or end.shape != group.shape
        or end.dtype != torch.bool
        or not code.is_floating_point()
        or code.requires_grad
        or group.requires_grad
    ):
        raise ValueError("expected detached V2 observations and episode boundaries")
    # Groups 1 and 2 require raw odor > detect and case 1 (hence not wall avoidance).
    return ((group == 1) | (group == 2)) & (code[..., 296] > 0.5)


@torch.no_grad()
def turn_events(code, group, end):
    present = _check(code, group, end)
    clear, agree = ppo_wave.cue_agreement(code, group)
    conflict = present & clear & ~agree
    reacquired = torch.zeros_like(conflict)
    # At t=0 there is no previous teacher case inside this rollout.
    reacquired[1:] = present[1:] & (group[:-1] == 3) & (code[:-1, :, 296] > 0.5) & ~end[:-1]
    return conflict, reacquired


@torch.no_grad()
def recent_odor(code, group, end):
    """Only same-episode, fully observed windows. Return a proxy, never a distance label."""
    present = _check(code, group, end)
    if len(group) < WIDTH:
        raise ValueError("cannot form a complete sensory window")
    mean = (code[..., 289] + code[..., 291]) * 0.5
    score = torch.zeros_like(mean)
    score[WIDTH - 1 :] = mean.unfold(0, WIDTH, 1).mean(-1)
    eligible = torch.zeros_like(present)
    eligible[WIDTH - 1 :] = present.unfold(0, WIDTH, 1).all(-1) & ~end[:-1].unfold(
        0, WIDTH - 1, 1
    ).any(-1)
    return score, eligible


@torch.no_grad()
def tails(score, eligible, strata):
    """Use observation ranks in each world and motion, shared across PPO epochs."""
    if (
        eligible.dtype != torch.bool
        or eligible.shape != score.shape
        or score.ndim != 2
        or score.requires_grad
        or strata.shape != score.shape[1:]
    ):
        raise ValueError("expected time-by-environment training scores")
    weak = torch.zeros_like(eligible)
    strong = torch.zeros_like(eligible)
    for i in range(WORLDS_MOTIONS):
        valid = eligible & (strata == i)
        count = valid.sum()
        k = torch.div(count, 4, rounding_mode="floor")
        # Sort a fixed size to avoid variable-length host transfers on CUDA.
        ranked = score.masked_fill(~valid, torch.inf).flatten().sort().values
        lo, hi = ranked[(k - 1).clamp_min(0)], ranked[(count - k).clamp(0, ranked.numel() - 1)]
        enough = (k > 0) & (hi >= lo + MIN_SPREAD)
        weak |= valid & enough & (score <= lo)
        strong |= valid & enough & (score >= hi)
    return weak, strong


@dataclass(frozen=True)
class Contrast:
    weak: torch.Tensor
    strong: torch.Tensor
    strata: torch.Tensor


def contrast_loss(speed, groups: Contrast, rows):
    """One-sided relative margin. A uniform change in speed has zero derivative."""
    strata = groups.strata[rows]
    if speed.shape != groups.weak[:, rows].shape:
        raise ValueError("inconsistent speed minibatch")
    delta, included = [], []
    for i in range(WORLDS_MOTIONS):
        group = strata == i
        weak = groups.weak[:, rows] & group
        strong = groups.strong[:, rows] & group
        nw, ns = weak.sum(), strong.sum()
        included.append((nw > 0) & (ns > 0))
        delta.append(
            speed.masked_fill(~weak, 0).sum() / nw.clamp_min(1)
            - speed.masked_fill(~strong, 0).sum() / ns.clamp_min(1)
        )
    ok = torch.stack(included)
    difference = torch.stack(delta)
    deficit = F.relu(TARGET - difference) / SCALE
    penalty = F.huber_loss(deficit, torch.zeros_like(deficit), reduction="none")
    total = ok.sum()
    loss = CONTRAST_COEF * penalty.masked_fill(~ok, 0).sum() / total.clamp_min(1)
    stats = torch.stack((total, difference.detach().masked_fill(~ok, 0).sum()))
    return loss, stats


@torch.no_grad()
def masks(arm, code, group, end, tags):
    if arm == "conflict":
        conflict, regained = turn_events(code, group, end)
        selected = conflict | regained
        weights = 1.0 + (TURN_MULTIPLIER - 1.0) * selected.to(code)
        return weights, dict(
            w2_conflict=conflict.sum(), w2_regained=regained.sum(), w2_selected=selected.sum()
        )
    if arm != "speed_contrast":
        raise ValueError("no special loss for this arm")
    if tags.shape != (code.size(1), 3) or not ((tags[:, :2] == 0) | (tags[:, :2] == 1)).all():
        raise ValueError("invalid world or motion stratum")
    strata = (tags[:, 0] * 2 + tags[:, 1]).to(code.device)
    score, eligible = recent_odor(code, group, end)
    weak, strong = tails(score, eligible, strata)
    return Contrast(weak, strong, strata), dict(
        w2_eligible=eligible.sum(), w2_weak=weak.sum(), w2_strong=strong.sum()
    )


FIELDS = {
    "conflict": {"w2_conflict", "w2_regained", "w2_selected"},
    "speed_contrast": {
        "w2_eligible",
        "w2_weak",
        "w2_strong",
        "w2_pairs",
        "w2_delta_sum",
        "w2_loss",
    },
}


def validate_metrics(row, arm, actor_on, cfg):
    keys = {k for k in row if k.startswith("w2_")}
    if keys != (FIELDS.get(arm, set()) if actor_on else set()):
        raise ValueError("unregistered Wave 2 metrics")
    if not keys:
        return
    steps = cfg["rows"] * cfg["rollout_steps"]
    for name in keys - {"w2_delta_sum", "w2_loss"}:
        x = row[name]
        if not (0 <= x <= steps and int(x) == x):
            raise ValueError("invalid auxiliary count")
    if arm == "conflict":
        c, r, n = (row[k] for k in ("w2_conflict", "w2_regained", "w2_selected"))
        if not max(c, r) <= n <= c + r:
            raise ValueError("invalid conflict coverage")
    else:
        n = row["w2_pairs"]
        if (
            n > WORLDS_MOTIONS * cfg["minibatches"] * row["epochs_run"]
            or row["w2_weak"] + row["w2_strong"] > row["w2_eligible"]
            or not 0 <= row["w2_loss"] <= 2
            or abs(row["w2_delta_sum"]) > 0.5 * n
            or (not n and row["w2_loss"] != 0)
        ):
            raise ValueError("invalid contrast coverage")
