"""Wave 2 training losses and schedules. Only the training collector retains ORN samples."""

import torch
from torch.nn import functional as F

from . import ppo_wave

REGISTRATION = "ea1c16c"
HOLDOUT = 89600
ARMS = ("conflict", "bias", "brake", "kl60")
ALGORITHM = "circuit-wave2-development"
BIAS = "core.bias"
BIAS_SHAPE = (1847,)
BIAS_RATE = 0.1
BIAS_RADIUS = 0.01
WIDTH = 20
SCALE = 0.05
BRAKE_COEF = 0.025
# D3 train only. V2 collector order: Puff curved/wander, then Wind curved/wander.
# Per stratum, 75th and 95th percentiles rounded to six decimals (wave2_precheck).
LEVELS = (
    (0.668190, 0.781992),
    (0.688016, 0.807486),
    (0.672670, 0.757655),
    (0.665522, 0.744828),
)
TURN_MULTIPLIER = 2.0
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
    if arm == "brake":
        spec.update(
            window=WIDTH,
            levels=[list(row) for row in LEVELS],
            scale=SCALE,
            weight=BRAKE_COEF,
            penalty="positive-teacher-excess-huber-v1",
            denominator="strong",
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


def empty_tail(rows, device):
    # -1 includes invalid observations and the boundary immediately after a reset.
    return torch.full((WIDTH - 1, rows), -1.0, dtype=torch.float32, device=device)


def verify_tail(saved, rows, required):
    """An incomplete training history must not silently turn into a fresh window."""
    if not required:
        if "brake_tail" in saved:
            raise ValueError("unexpected braking history")
        return
    x = saved.get("brake_tail")
    if (
        not isinstance(x, torch.Tensor)
        or x.shape != (WIDTH - 1, rows)
        or x.dtype != torch.float32
        or x.requires_grad
        or not (((x >= 0) & (x <= 1)) | (x == -1)).all()
    ):
        raise ValueError("invalid or missing braking history")


@torch.no_grad()
def braking(code, group, end, tags, tail):
    """Form causal, complete 1 s windows independently in each training trajectory.

    A terminal observation still supervises its own decision. No subsequent
    decision in a reset environment can inherit that observation.
    """
    present = _check(code, group, end)
    n = code.size(1)
    if (
        tags.shape != (n, 3)
        or not ((tags[:, :2] == 0) | (tags[:, :2] == 1)).all()
        or tail.shape != (WIDTH - 1, n)
        or tail.dtype != code.dtype
        or tail.device != code.device
        or tail.requires_grad
    ):
        raise ValueError("invalid training history or stratum")
    level = (code[..., 289] + code[..., 291]) * 0.5
    series = torch.cat((tail, level.masked_fill(~present | end, -1)))
    prior = series[:-1].unfold(0, WIDTH - 1, 1)
    valid = present & (prior >= 0).all(-1)
    score = ((prior.sum(-1) + level) / WIDTH).masked_fill(~valid, 0)
    index = (2 * tags[:, 0] + tags[:, 1]).to(device=code.device, dtype=torch.long)
    lo, hi = code.new_tensor(LEVELS)[index].unbind(-1)
    ramp = ((score - lo) / (hi - lo)).clamp(0, 1)
    weight = ramp.masked_fill(~valid | (group != 1), 0)
    # Clone so checkpoints do not retain a whole rollout's allocation.
    return weight, series[-(WIDTH - 1) :].clone(), score, valid


def brake_loss(speed, teacher, weight, group):
    """No reward for speed increases. Preserve the full strong-group denominator."""
    if (
        speed.shape != teacher.shape
        or speed.shape != weight.shape
        or speed.shape != group.shape
        or teacher.requires_grad
        or weight.requires_grad
    ):
        raise ValueError("invalid one-sided brake supervision")
    strong = group == 1
    excess = F.relu(speed - teacher)
    huber = F.huber_loss(excess / SCALE, torch.zeros_like(speed), reduction="none")
    active = weight.masked_fill(~strong, 0)
    loss = BRAKE_COEF * (active * huber).sum() / strong.sum().clamp_min(1)
    return loss, (active * excess.detach()).sum()


@torch.no_grad()
def masks(arm, code, group, end, tags):
    if arm != "conflict":
        raise ValueError("expected conflict supervision")
    conflict, regained = turn_events(code, group, end)
    selected = conflict | regained
    weights = 1.0 + (TURN_MULTIPLIER - 1.0) * selected.to(code)
    return weights, dict(
        w2_conflict=conflict.sum(), w2_regained=regained.sum(), w2_selected=selected.sum()
    )


FIELDS = {
    "conflict": {"w2_conflict", "w2_regained", "w2_selected"},
    "brake": {"w2_eligible", "w2_selected", "w2_mass", "w2_excess", "w2_loss"},
}


def validate_metrics(row, arm, actor_on, cfg):
    keys = {k for k in row if k.startswith("w2_")}
    if keys != (FIELDS.get(arm, set()) if actor_on else set()):
        raise ValueError("unregistered Wave 2 metrics")
    if not keys:
        return
    steps = cfg["rows"] * cfg["rollout_steps"]
    for name in keys - {"w2_excess", "w2_loss", "w2_mass"}:
        x = row[name]
        if not (0 <= x <= steps and int(x) == x):
            raise ValueError("invalid auxiliary count")
    if arm == "conflict":
        c, r, n = (row[k] for k in ("w2_conflict", "w2_regained", "w2_selected"))
        if not max(c, r) <= n <= c + r:
            raise ValueError("invalid conflict coverage")
    else:
        n, mass, excess = (row[k] for k in ("w2_selected", "w2_mass", "w2_excess"))
        if (
            n > row["w2_eligible"]
            or not 0 <= mass <= n
            or (mass > 0) != (n > 0)
            or not 0 <= excess <= 0.5 * mass + 1e-5
            or not 0 <= row["w2_loss"] <= BRAKE_COEF * 0.5 / SCALE
            or (not n and (row["w2_loss"] != 0 or excess != 0))
        ):
            raise ValueError("invalid brake coverage")
