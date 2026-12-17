"""Step 2 auxiliary losses. No policy, deployment state or inference code lives here."""

import math

import torch
import torch.nn.functional as F
from flytrack_v2.train import ppo
from flytrack_v2.train.config import WORLD_NAMES

from . import ppo_bias3, ppo_wave, ppo_wave2

ARMS = ("turn", "center", "gap")
WIND = WORLD_NAMES.index("wind")
PUFF = WORLD_NAMES.index("v1compat")
SCALE = 0.05
WEIGHT = 0.05
BATCH_FIELDS = ("step2_batches", "step2_puff", "step2_wind", "step2_samples")
FIELDS = frozenset((*BATCH_FIELDS, "step2_loss"))


def recipe(arm):
    if arm == "turn":
        return dict(arm=arm, version=1, wind_case1_multiplier=2.0)
    if arm == "center":
        return dict(arm=arm, version=1, scale=SCALE, weight=WEIGHT, target_m_s=0.20)
    if arm == "gap":
        return dict(arm=arm, version=1, scale=SCALE, weight=WEIGHT, by_world=True)
    raise ValueError("unregistered Step 2 objective")


def check_guidance(config, baseline):
    """Require the complete, fixed development recipe for a treatment."""
    spec = config.get("step2")
    if not isinstance(spec, dict) or spec != recipe(spec.get("arm")):
        raise ValueError("unregistered Step 2 recipe")
    a3 = dict(baseline, occlusion_speed=dict(baseline["occlusion_speed"], coef=0.10))
    if config != dict(a3, step2=spec):
        raise ValueError("Step 2 changes one factor relative to A-3")
    return spec["arm"]


def check_metrics(row, arm, plan, cfg):
    actual = FIELDS.intersection(row)
    if not arm or not plan.actor_on:
        if actual:
            raise ValueError("unexpected Step 2 metrics")
        return
    if actual != FIELDS or not all(
        isinstance(row[k], float) and math.isfinite(row[k]) and row[k] >= 0 for k in FIELDS
    ):
        raise ValueError("missing or invalid Step 2 metrics")
    n, p, w, s = (row[k] for k in BATCH_FIELDS)
    if (
        not all(x.is_integer() for x in (n, p, w, s))
        or not max(p, w) <= n <= p + w
        or n > row["epochs_run"] * cfg["minibatches"]
        or not (p + w) * (2 if arm == "gap" else 1)
        <= s
        <= n * cfg["micro_batch"] * cfg["rollout_steps"]
        or (not n and row["step2_loss"] != 0)
        or (arm == "turn" and p)
    ):
        raise ValueError("inconsistent Step 2 coverage")


def auxiliary(arm, mode, speed_label, turn_label, group, world, wind_valid, turn_counts):
    """One complete shuffled minibatch. Group codes are determined by the frozen teacher.

    1/2 are case 1 strong/weak, 3 is case 2, 4 is post-occlusion visible,
    and 0 includes wall avoidance. The original losses are calculated separately.
    """
    if (
        mode.shape != (*group.shape, 2)
        or group.ndim != 2
        or len(world.shape) != 1
        or len(world) != group.shape[1]
        or wind_valid.shape != group.shape
        or speed_label.shape != group.shape
        or turn_label.shape != group.shape
        or wind_valid.dtype != torch.bool
        or speed_label.requires_grad
        or turn_label.requires_grad
    ):
        raise ValueError("invalid auxiliary inputs")
    v = mode[..., 0]
    zero = v.new_zeros(())
    present = (group == 1) | (group == 2)
    wind = world[None, :] == WIND
    puff = world[None, :] == PUFF
    if arm == "turn":
        include = wind & wind_valid & present
        # The ORIGINAL per-group counts and number of nonempty groups are retained.
        # Add the selected summands once more, including the original 0.20 coefficient.
        extra = ppo.occlusion_speed_term(
            mode[..., 1], turn_label, torch.where(include, group, 0), turn_counts, 0.5
        )
        loss = 0.20 * extra
    elif arm == "center":
        include = present | (group == 3)
        count = include.sum()
        mean = v.masked_fill(~include, 0).sum() / count.clamp_min(1)
        loss = WEIGHT * torch.where(count > 0, F.huber_loss((mean - 0.20) / SCALE, zero), zero)
    elif arm == "gap":
        terms = []
        include = torch.zeros_like(present)
        valid_worlds = zero
        for mask in (puff, wind):
            strong = mask & (group == 1)
            weak = mask & (group == 2)
            ns, nw = strong.sum(), weak.sum()
            good = (ns > 0) & (nw > 0)

            def difference(x, strong=strong, weak=weak, ns=ns, nw=nw):
                return x.masked_fill(~weak, 0).sum() / nw.clamp_min(1) - x.masked_fill(
                    ~strong, 0
                ).sum() / ns.clamp_min(1)

            error = (difference(v) - difference(speed_label)) / SCALE
            terms.append(torch.where(good, F.huber_loss(error, zero), zero))
            include |= good & (strong | weak)
            valid_worlds = valid_worlds + good
        loss = WEIGHT * sum(terms) / valid_worlds.clamp_min(1)
    else:
        raise ValueError("unregistered Step 2 arm")
    counts = torch.stack(
        (include.any(), (include & puff).any(), (include & wind).any(), include.sum())
    )
    return loss, counts.detach()


def guided_update(
    policy,
    critic,
    actor_optimizer,
    critic_optimizer,
    rollout,
    settings,
    *,
    objective,
    tags,
    brake=None,
    bias_trial=None,
    recovery=None,
    actor_on,
    kick_lambda,
    micro_batch,
    generator,
    speed_coef,
    speed_scale_m_s,
    turn_coef,
    turn_scale_rad_s,
    speed_trains_readout,
    speed_groups,
    turn_groups,
):
    """Use V2's latent PPO/GAE and full-size replay, adding one scalar before backpropagation.

    The nonlinear mean and difference terms must see the whole minibatch at once.
    Warmup and the unmodified A-3 comparison continue to use V2's original update.
    """
    if recovery is not None and (objective != "conflict" or bias_trial is not None):
        raise ValueError("pursuit loss requires the unchanged conflict supervisor")
    if (objective in ppo_bias3.ARMS) != (bias_trial is not None):
        raise ValueError("missing or unexpected bias treatment")
    if bias_trial is not None:
        if bias_trial.arm != objective or settings.grad_clip != ppo_bias3.CLIP:
            raise ValueError("unmatched bias trial")
        if objective == "combine":
            objective = "conflict"
    n = rollout.code.shape[1]
    k = settings.minibatches
    if (
        objective not in (*ARMS, "advisor", "conflict", "brake", *ppo_bias3.ARMS)
        or (objective == "brake") != (brake is not None)
        or not actor_on
        or speed_trains_readout
        or k < 1
        or n % k
        or n // k != micro_batch
        or (speed_coef, speed_scale_m_s, turn_coef, turn_scale_rad_s) != (0.1, 0.05, 0.2, 0.5)
        or speed_groups != ppo.SPEED_GROUPS
        or turn_groups != ppo.TURN_GROUPS
        or tags.shape != (n, 3)
        or not ((tags[:, 0] == WIND) | (tags[:, 0] == PUFF)).all()
        or rollout.code.shape[-1] != 298
        or rollout.code.requires_grad
        or any(x is None for x in (rollout.speed_label, rollout.turn_label, rollout.speed_group))
        or (kick_lambda > 0 and rollout.teacher_mean is None)
    ):
        raise ValueError("Step 2 needs a complete fixed-readout A-3 minibatch")
    device = rollout.code.device
    world = tags[:, 0].to(device)
    # VO2 sensory encoding ends in the four finite validity flags. Only use the last
    # flag for selecting supervision on Wind, never to compute a command.
    wind_valid = rollout.code[..., -1] > 0.5
    advantages, returns, values = ppo.advantages_and_returns(
        critic, rollout, settings.gamma, settings.gae_lambda
    )
    target = returns * (1 - settings.gamma)
    normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    speed_table = ppo.group_table(speed_groups, device)
    turn_table = ppo.group_table(turn_groups, device)
    adaptive = objective == "advisor"
    if adaptive:
        (speed_weights, turn_weights, policy_weights), diagnostics = ppo_wave.advisor(rollout)
    second = objective in ("conflict", "brake")
    if objective == "conflict":
        selection, diagnostics = ppo_wave2.masks(
            objective,
            rollout.code,
            rollout.speed_group,
            rollout.terminated | rollout.truncated,
            tags,
        )
    if objective == "brake":
        selection, valid = brake
        diagnostics = dict(
            w2_selected=(selection > 0).sum(),
            w2_eligible=valid.sum(),
            w2_mass=selection.sum(),
        )
        excess_sum = rollout.code.new_zeros(())
    aggregate = rollout.code.new_zeros(4, dtype=torch.long)
    extra_sum = rollout.code.new_zeros(())
    for _epoch in range(settings.epochs):
        order = torch.randperm(n, generator=generator, device="cpu").to(device)
        metrics = {}
        for rows in order.split(micro_batch):
            actor_optimizer.zero_grad(set_to_none=True)
            critic_optimizer.zero_grad(set_to_none=True)
            group = rollout.speed_group[:, rows]
            counts = ppo.speed_group_counts(group)
            turn_counts = torch.where(turn_table[1:] > 0, counts, 0.0)
            counts = torch.where(speed_table[1:] > 0, counts, 0.0)
            residual = critic(rollout.features[:, rows]) - target[:, rows]
            value = (0.5 * residual.square()).mean()
            logp, entropy, means, activity, mode = ppo._actor_replay(
                policy, rollout, rows, speed_readout=False
            )
            log_ratio = logp - rollout.logp[:, rows]
            ratio = log_ratio.exp()
            adv = normalized[:, rows]
            clipped = ratio.clamp(1 - settings.clip, 1 + settings.clip)
            surrogate = torch.minimum(ratio * adv, clipped * adv)
            if adaptive:
                surrogate = surrogate * policy_weights[:, rows]
            policy_loss = -surrogate.mean()
            loss = (
                settings.value_coef * value
                + policy_loss
                - settings.entropy_coef * entropy.mean()
                + settings.activity_coef * activity.mean()
            )
            terms = dict(
                value_loss=value.detach(),
                policy_loss=policy_loss.detach(),
                entropy=entropy.mean().detach(),
                approx_kl=((ratio - 1) - log_ratio).mean().detach(),
                clip_fraction=((ratio - 1).abs() > settings.clip).float().mean().detach(),
            )
            if kick_lambda > 0:
                kl = ppo.gaussian_kl(
                    rollout.teacher_mean[:, rows], rollout.teacher_log_std, means, policy.log_std
                ).mean()
                loss = loss + kick_lambda * kl
                terms["kl_teacher"] = kl.detach()
            sl = rollout.speed_label[:, rows]
            tl = rollout.turn_label[:, rows]
            if adaptive:
                speed = ppo_wave.weighted_term(
                    mode[..., 0],
                    sl,
                    speed_table[group.long()],
                    counts,
                    speed_scale_m_s,
                    speed_weights[:, rows],
                )
                turn = ppo_wave.weighted_term(
                    mode[..., 1],
                    tl,
                    turn_table[group.long()],
                    turn_counts,
                    turn_scale_rad_s,
                    turn_weights[:, rows],
                )
                bonus = loss.new_zeros(())
            else:
                speed = ppo.occlusion_speed_term(
                    mode[..., 0], sl, speed_table[group.long()], counts, speed_scale_m_s
                )
                if objective == "conflict":
                    turn = ppo_wave.weighted_term(
                        mode[..., 1],
                        tl,
                        turn_table[group.long()],
                        turn_counts,
                        turn_scale_rad_s,
                        selection[:, rows],
                    )
                    bonus = loss.new_zeros(())
                else:
                    turn = ppo.occlusion_speed_term(
                        mode[..., 1], tl, turn_table[group.long()], turn_counts, turn_scale_rad_s
                    )
                    if objective == "brake":
                        bonus, excess = ppo_wave2.brake_loss(
                            mode[..., 0], sl, selection[:, rows], group
                        )
                        excess_sum += excess
                    elif bias_trial is not None:
                        bonus = loss.new_zeros(())
                    else:
                        bonus, coverage = auxiliary(
                            objective,
                            mode,
                            sl,
                            tl,
                            group,
                            world[rows],
                            wind_valid[:, rows],
                            turn_counts,
                        )
                        aggregate += coverage
                    extra_sum += bonus.detach()
            if bias_trial is not None:
                bonus = bias_trial.loss(mode[..., 0], rows)
            if recovery is not None:
                # Inputs to this term are fixed before backpropagation. The
                # policy has already acted using only its recurrent state and code.
                bonus = recovery.loss(mode, tl, rows)
            terms.update(speed_loss=speed.detach(), turn_loss=turn.detach())
            exact = speed_coef * speed + turn_coef * turn
            (loss + exact + bonus).backward()
            terms["critic_grad_norm"] = ppo._clip_and_step(critic_optimizer, settings.grad_clip)
            terms["actor_grad_norm"] = (
                bias_trial.step(actor_optimizer)
                if bias_trial is not None
                else ppo._clip_and_step(actor_optimizer, settings.grad_clip)
            )
            if not torch.isfinite(terms["actor_grad_norm"] + terms["critic_grad_norm"]):
                raise ValueError("nonfinite Step 2 gradient")
            for key, val in terms.items():
                metrics[key] = metrics.get(key, 0.0) + val / k
        if float(metrics["approx_kl"]) > 1.5 * settings.target_kl:
            break
    metrics["explained_variance"] = 1 - (returns - values).var() / returns.var().clamp_min(1e-8)
    metrics["value_mean"] = values.mean()
    metrics["return_mean"] = returns.mean()
    metrics["epochs_run"] = rollout.code.new_tensor(float(_epoch + 1))
    if objective == "brake":
        diagnostics.update(
            w2_excess=excess_sum / (_epoch + 1), w2_loss=extra_sum / ((_epoch + 1) * k)
        )
    if bias_trial is not None:
        metrics.update(bias_trial.metrics())
        if second:
            metrics.update(diagnostics)
        return metrics
    if recovery is not None:
        metrics.update(recovery.metrics())
    if adaptive or second:
        metrics.update(diagnostics)
        return metrics
    metrics.update(zip(BATCH_FIELDS, aggregate, strict=True))
    metrics["step2_loss"] = extra_sum / ((_epoch + 1) * k)
    return metrics
