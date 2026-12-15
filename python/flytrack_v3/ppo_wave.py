"""Wave 1 training treatments. No policy, evaluation or deployment hook.

The unit used for comparison is 32 * 1024 environment steps. A longer rollout
retains the same number of environment columns and samples per optimizer step.
"""

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from flytrack_v2.train import ppo

ARMS = ("heading", "advisor", "r64", "r128")
ALGORITHM = "circuit-wave1-development"
UNITS = 306
START = "2200e81cf79c9a9159b4890346177ab4f293116817a038bf72a5e47c7113aed4"
DYNAMICS = "fff70abc5d732977e3d4162cbb95be2e5775d39b47cd797e6b830dc0007c8b63"
GATE = "09eeb153a6ee6e2b8ea60e83a0bef3ed1072ffbc17a56a97b2941ba3cc7a3121"
HOLDOUT = 76300
REGISTRATION = "87ffe95"
RIDGE = 0.01
MAX_COST = 0.08
RESOLUTION = 1e-5
AXES = ("speed", "turn")


def recipe(arm):
    if arm not in ARMS:
        raise ValueError("unknown Wave 1 arm")
    spec = dict(
        arm=arm,
        registration=REGISTRATION,
        start=START,
        equivalent_updates=UNITS,
        checkpoint_units=96,
        samples_per_batch=4096,
    )
    if arm == "heading":
        spec.update(
            angles=[15, 45, 180],
            costs=[0, MAX_COST / 2, MAX_COST],
            scope="occluded-teacher-groups-1-3-after-action",
        )
    if arm == "advisor":
        spec.update(
            folds="environment-parity",
            ridge=RIDGE,
            scales=[0.05, 0.5],
            threshold=RESOLUTION,
            weight_bounds=[0.5, 1.5],
            observations=298,
        )
    return spec


def configure(base, arm):
    if (
        base["rows"],
        base["rollout_steps"],
        base["updates"],
        base["minibatches"],
        base["micro_batch"],
        base["epochs"],
    ) != (1024, 32, 306, 8, 128, 4):
        raise ValueError("unmatched Wave 1 base")
    spec = recipe(arm)
    factor = {"r64": 2, "r128": 4}.get(arm, 1)
    return dict(
        base,
        wave1=spec,
        rollout_steps=32 * factor,
        updates=math.ceil(UNITS / factor),
        minibatches=8 * factor,
        micro_batch=128 // factor,
        warmup={k: 20 // factor for k in ("critic_only_updates", "actor_ramp_updates")},
        occlusion_speed=dict(base["occlusion_speed"], coef=0.10),
    )


def units(cfg, step):
    return min(step * (cfg["rollout_steps"] // 32), UNITS)


def count(cfg, unit):
    if type(unit) is not int or not 1 <= unit <= UNITS:
        raise ValueError("invalid equivalent budget")
    n = math.ceil(unit * 32 / cfg["rollout_steps"])
    if units(cfg, n) != unit:
        raise ValueError("partial rollouts are reserved for the final tail")
    return n


def update_config(cfg, u):
    if "wave1" not in cfg:
        return cfg
    n = units(cfg, u + 1) - units(cfg, u)
    if u < 0 or n < 1:
        raise ValueError("past the registered horizon")
    return dict(cfg, rollout_steps=n * 32, minibatches=n * 8, micro_batch=128 // n)


def plan(cfg, u):
    if "wave1" not in cfg:
        return ppo.schedule(u, cfg)
    base = dict(cfg, updates=UNITS, warmup=dict(critic_only_updates=20, actor_ramp_updates=20))
    spans = [ppo.schedule(i, base) for i in range(units(cfg, u), units(cfg, u + 1))]
    if not spans or len({p.actor_on for p in spans}) != 1:
        raise ValueError("rollout straddles a warmup boundary")

    def average(key):
        return sum(getattr(p, key) for p in spans) / len(spans)

    return ppo.Schedule(
        spans[0].actor_on, average("actor_lr"), average("critic_lr"), average("kick_lambda")
    )


def heading_cost(angle, groups):
    """Post-action, pre-reset angle, masked by the action's pre-decision teacher group."""
    if angle.shape != groups.shape or not torch.isfinite(angle).all():
        raise ValueError("missing or nonfinite post-action bearing")
    degrees = torch.rad2deg(angle.abs())
    slope_a = ((degrees - 15) / 30).clamp(0, 1)
    slope_b = ((degrees - 45) / 135).clamp(0, 1)
    return (MAX_COST / 2) * (slope_a + slope_b) * ((groups >= 1) & (groups <= 3))


class _Angles:
    def __init__(self, world):
        self.world = world
        self.after = []

    def __getattr__(self, k):
        return getattr(self.world, k)

    def step(self, action):
        result = self.world.step(action)
        self.after.append(result.info["bearing_rad"].detach().clone())
        return result


@torch.no_grad()
def collect_heading(collector, steps, *, kickstart):
    worlds = collector.worlds
    if len(worlds) != 4:
        raise ValueError("require four matched instances")
    taps = [_Angles(world) for world in worlds]
    collector.worlds = taps
    try:
        rollout, stats = collector.collect_ppo(steps, kickstart=kickstart)
    finally:
        collector.worlds = worlds
    angle = torch.cat([torch.stack(x.after) for x in taps], dim=1).to(rollout.reward)
    if angle.shape != rollout.reward.shape or len(angle) != steps:
        raise ValueError("misaligned heading evidence")
    group = rollout.speed_group
    eligible = (group >= 1) & (group <= 3)
    if torch.any(eligible & (rollout.features[..., 16] != 1)):
        raise ValueError("visible samples included in heading supervision")
    # The collector only fills final_features for forced resets. All other
    # terminal bearings must come directly from world.step, never the next episode.
    keep = ~(rollout.terminated[:-1] | rollout.truncated[:-1])
    xy = torch.stack([angle[:-1].cos(), angle[:-1].sin()], dim=-1)
    if not torch.allclose(xy[keep], rollout.features[1:, :, 3:5][keep], atol=2e-5, rtol=0):
        raise ValueError("heading and next pre-action state disagree")
    delta = heading_cost(angle, group)
    reward = rollout.reward - delta
    return replace(rollout, reward=reward), dict(
        stats,
        heading_cost=delta.mean(),
        heading_peak=delta.max(),
        heading_active=(delta > 0).float().mean(),
        heading_eligible=eligible.float().mean(),
        heading_reward=reward.mean(),
    )


@torch.no_grad()
def crossfit(code, label, eligible):
    """Out-of-fold linear teacher imitator. No features from the privileged critic.

    Hold entire environment columns out, including all their time steps. The
    fit is discarded after this rollout. Labels and groups are never predictors.
    """
    if (
        code.ndim != 3
        or code.shape[:2] != eligible.shape
        or label.shape != eligible.shape
        or code.size(-1) != 298
        or eligible.dtype != torch.bool
        or code.size(1) % 2
        or code.requires_grad
        or label.requires_grad
    ):
        raise ValueError("invalid cross-fit inputs")
    pred = torch.zeros_like(label)
    supported = torch.zeros_like(eligible)
    eye = torch.eye(code.size(-1), device=code.device, dtype=torch.float64)
    for fold in (0, 1):
        train = slice(1 - fold, None, 2)
        test = slice(fold, None, 2)
        use = eligible[:, train]
        x = code[:, train][use].double()
        if len(x) < 2:
            continue
        y = label[:, train][use].double()
        center = x.mean(dim=0)
        scale = x.std(dim=0, correction=0).clamp_min(1e-6)
        x = (x - center) / scale
        weights = torch.linalg.solve(x.T @ x + (len(x) * RIDGE) * eye, x.T @ (y - y.mean()))
        # Compute held-out values only at scored steps.
        query = eligible[:, test]
        features = code[:, test][query].double()
        pred[:, test][query] = (((features - center) / scale) @ weights + y.mean()).to(label)
        supported[:, test] = query
    if not torch.isfinite(pred).all():
        raise ValueError("nonfinite auxiliary teacher estimate")
    return pred, supported


def cue_agreement(code, group):
    # V2 sensory layout is L-full, L-partial, R-full, R-partial, then wind L,R.
    odor = code[..., 289] - code[..., 291]
    wind = code[..., 292] - code[..., 293]
    clear = ((group == 1) | (group == 2)) & (code[..., 296] > 0.5) & (code[..., 297] > 0.5)
    clear = clear & (odor.abs() > RESOLUTION) & (wind.abs() > RESOLUTION)
    return clear, (odor.sign() == wind.sign())


def confidence(predicted, teacher, scale, clear, agree):
    q = torch.exp(-0.5 * ((predicted - teacher) / scale).square())
    return torch.where(clear, 0.5 * (q + agree.to(q)), q)


@torch.no_grad()
def advisor(rollout):
    code, group = rollout.code, rollout.speed_group
    if group.shape != code.shape[:2] or (group > 4).any() or (group < 0).any():
        raise ValueError("invalid advisor groups")
    clear, agree = cue_agreement(code, group)
    allowed = (group > 0, (group > 0) & (group < 4))
    aux = []
    log = {}
    rl = code.new_zeros(group.shape)

    def mean(x, mask):
        return x.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)

    for axis, y, scale, valid in zip(
        AXES, (rollout.speed_label, rollout.turn_label), (0.05, 0.5), allowed, strict=True
    ):
        predicted, supported = crossfit(code, y, valid)
        prob = confidence(predicted, y, scale, clear, agree)
        # Neutral on empty opposite folds, invalid cues, and unlabelled axes
        # are distinct: missing cues alone still permit a predictability test.
        weight = torch.where(supported, 0.5 + prob, 1.0)
        aux.append(weight)
        rl += torch.where(valid, 2 - weight, 0.0)
        log["advisor_" + axis] = mean(weight, valid)
        log["advisor_" + axis + "_support"] = supported.sum()
        log["advisor_" + axis + "_error"] = mean((predicted - y).abs(), supported)
    rl = torch.where(allowed[1], rl / 2, torch.where(allowed[0], rl, 1.0))
    log["advisor_policy"] = mean(rl, allowed[0])
    for name, mask in (("aligned", clear & agree), ("conflict", clear & ~agree)):
        log["advisor_" + name + "_n"] = mask.sum()
        log["advisor_" + name + "_weight"] = mean((aux[0] + aux[1]) / 2, mask)
    return (*aux, rl), log


def weighted_term(mode, label, group, counts, scale, weight):
    """V2's original denominators. Missing groups, including catch-up for turn, stay out."""
    if weight.requires_grad or mode.shape != weight.shape:
        raise ValueError("training weights must be detached and aligned")
    error = F.huber_loss((mode - label) / scale, torch.zeros_like(mode), reduction="none")
    norm = torch.cat((counts.new_zeros(1), 1 / counts.clamp_min(1)))[group.long()]
    return (error * norm * weight).sum() / (counts > 0).sum().clamp_min(1)


def validate_metrics(row, arm, on):
    heading = {
        "heading_cost",
        "heading_peak",
        "heading_active",
        "heading_eligible",
        "heading_reward",
    }
    advice = {
        "advisor_policy",
        "advisor_aligned_n",
        "advisor_aligned_weight",
        "advisor_conflict_n",
        "advisor_conflict_weight",
    }
    advice.update("advisor_" + a + s for a in AXES for s in ("", "_support", "_error"))
    keys = {k for k in row if k.startswith(("advisor_", "heading_"))}
    expected = heading if arm == "heading" else advice if arm == "advisor" and on else set()
    if keys != expected:
        raise ValueError("wave measurements and configuration disagree")
    if expected == heading and not (
        0 <= row["heading_cost"] <= row["heading_peak"] + 1e-7
        and row["heading_peak"] <= MAX_COST + 1e-7
        and 0 <= row["heading_active"] <= row["heading_eligible"] <= 1
        and abs(row["heading_reward"] + row["heading_cost"] - row["reward_per_step"]) < 3e-6
    ):
        raise ValueError("invalid heading reward")
    if expected == advice:
        for name, low, high in (("aligned", 1.0, 1.5), ("conflict", 0.5, 1.0)):
            count = row["advisor_" + name + "_n"]
            value = row["advisor_" + name + "_weight"]
            if not (
                0 <= count <= 32768
                and int(count) == count
                and (low - 1e-6 <= value <= high + 1e-6 if count else value == 0)
            ):
                raise ValueError("invalid cue agreement diagnostics")
        for axis in AXES:
            n = row["advisor_" + axis + "_support"]
            if not 0 <= n <= 32768 or int(n) != n or row["advisor_" + axis + "_error"] < 0:
                raise ValueError("invalid held-out sample coverage")
        for k in (*AXES, "policy"):
            value = row["advisor_" + k]
            if not (value == 0 or 0.5 - 1e-6 <= value <= 1.5 + 1e-6):
                raise ValueError("invalid advisor coefficient")
