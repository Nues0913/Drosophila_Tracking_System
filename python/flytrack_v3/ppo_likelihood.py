"""Training-only marginal likelihood of the original world's applied actions.

The actor and its recurrent replay still produce the same two latent means.
Only after collection do we recover the physical interval from critic data.
No trajectory information is installed on the policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from flytrack_v2.interfaces import ActionDistribution
from flytrack_v2.train import ppo
from torch import Tensor

SHARES = (
    "speed_limited_share",
    "turn_limited_share",
    "either_limited_share",
    "both_limited_share",
    "disabled_share",
)


def check_shares(row, enabled):
    if not enabled:
        if any(k in row for k in SHARES):
            raise ValueError("unexpected physical action history")
        return
    if not all(k in row and 0 <= row[k] <= 1 for k in SHARES):
        raise ValueError("missing or invalid physical action history")
    speed, turn, either, both, disabled = (row[k] for k in SHARES)
    if (
        both > min(speed, turn)
        or max(speed, turn) > either
        or either + disabled > 1 + 1e-6
        or abs(speed + turn - either - both) > 1e-6
    ):
        raise ValueError("inconsistent motion limits")


def applied_spec():
    return dict(
        name="applied-action-v2",
        boundary="float32-applied-equality",
        approximation="continuous-tails-and-interior",
        dt=0.05,
        speed_max=0.5,
        turn_max=1.5,
        linear_accel=1.0,
        angular_accel=3.0,
    )


def _score(mean, point, side, sigma):
    """Unnormalized log probabilities in float64. Constants cancel for frozen sigma.

    side = -1 for the lower atom, +1 for the upper atom, 0 for a density.
    The upper tail uses log Phi(-x) directly, avoiding subtraction from one.
    """
    standardized = (mean.double() - point) / sigma
    return torch.where(
        side == 0, -0.5 * standardized.square(), torch.special.log_ndtr(side * standardized)
    )


@dataclass(frozen=True)
class AppliedLogRatio:
    point: Tensor
    side: Tensor
    sigma: Tensor
    old: Tensor
    active: Tensor

    def __call__(self, mean, rows):
        """Re-score only the current PPO rows. Rows can be shuffled or split."""
        prior = self.old[:, rows]
        if mean.shape != prior.shape:
            raise ValueError("misaligned applied-action minibatch")
        score = _score(mean, self.point[:, rows], self.side[:, rows], self.sigma)
        # With no live sensor, the original world forces a stop for every draw.
        ratio = torch.where(self.active[:, rows], (score - prior).sum(-1), 0.0)
        ratio = ratio.to(mean.dtype)
        if not ratio.isfinite().all():
            raise ValueError("non-finite applied-action ratio")
        return ratio


def _velocity(features, speed):
    # Columns 7 and 8 belong to the critic. Speed alone is normalized.
    return torch.stack((features[..., 7] * speed, features[..., 8]), -1)


def verify_applied_boundary(collection, rows):
    """The independently recorded last motion must match the restored worlds."""
    previous = collection.get("applied_previous")
    worlds = collection.get("worlds", [])
    spec = applied_spec()
    if (
        rows < 1
        or not isinstance(previous, Tensor)
        or previous.shape != (rows, 2)
        or previous.dtype != torch.float32
        or not previous.isfinite().all()
        or (previous[:, 0] < 0).any()
        or (previous[:, 0] > spec["speed_max"]).any()
        or (previous[:, 1].abs() > spec["turn_max"]).any()
        or len(worlds) != 4
        or rows % 4
    ):
        raise ValueError("missing or invalid applied-action boundary")
    for world, expected in zip(worlds, previous.chunk(4), strict=True):
        action = world["state"].get("action")
        steps = world["state"].get("steps")
        if (
            not isinstance(action, Tensor)
            or action.dtype != previous.dtype
            or action.device != previous.device
            or not torch.equal(action, expected)
            or not isinstance(steps, Tensor)
            or steps.shape != (len(expected),)
            or action[steps == 0].count_nonzero()
        ):
            raise ValueError("applied-action boundary disagrees with saved world")


@torch.no_grad()
def applied_ratio(rollout, trace, log_std, contract, *, measure_only=False):
    """Derive the score after checking each transition, including terminal rows."""
    spec = applied_spec()
    if (
        contract.control_dt != spec["dt"]
        or contract.v_max != spec["speed_max"]
        or contract.omega_max != spec["turn_max"]
        or contract.linear_accel_max != spec["linear_accel"]
        or contract.angular_accel_max != spec["angular_accel"]
        or log_std.requires_grad
        or log_std.shape != (2,)
        or not trace
        or len(trace) != len(rollout.latent)
    ):
        raise ValueError("expected the frozen action distribution and original limits")
    mean, actual, active = (torch.stack(t) for t in zip(*trace, strict=True))
    latent = rollout.latent
    features = rollout.features
    if (
        latent.ndim != 3
        or latent.shape[-1] != 2
        or mean.shape != latent.shape
        or actual.shape != latent.shape
        or active.shape != latent.shape[:2]
        or active.dtype != torch.bool
        or features.shape != (*active.shape, 24)
        or rollout.logp.shape != active.shape
        or any(
            x.dtype != torch.float32 or x.device != mean.device
            for x in (log_std, mean, actual, latent, features, rollout.logp)
        )
    ):
        raise ValueError("misaligned applied-action trace")

    speed, turn = contract.v_max, contract.omega_max
    dist = ActionDistribution(mean, log_std, speed, turn)
    if not torch.allclose(dist.log_prob(latent), rollout.logp, atol=2e-6, rtol=2e-6):
        raise ValueError("inconsistent behavior probabilities")
    previous = _velocity(features, speed).double()
    step = previous.new_tensor([contract.linear_accel_max, contract.angular_accel_max])
    step = step * contract.control_dt
    low, high = previous - step, previous + step
    left = previous.new_tensor([0.0, -turn])
    right = previous.new_tensor([speed, turn])
    raw = dist.squash(latent).double()
    expected = torch.where(active[..., None], raw.clamp(low, high).clamp(left, right), 0.0)
    if (
        not ((previous >= left) & (previous <= right)).all()
        or not torch.equal(actual, expected.float())
        or not torch.isfinite(latent).all()
    ):
        raise ValueError("physical action disagrees with the pre-reset transition")
    if len(trace) > 1:
        done = rollout.terminated[:-1] | rollout.truncated[:-1]
        following = torch.where(done[..., None], 0.0, actual[:-1])
        if not torch.equal(following, previous[1:].float()):
            raise ValueError("misaligned action history across a rollout")

    # The world's final float32 rounding can merge an interior draw with a
    # limited draw. Give the entire boundary class the same continuous tail
    # at the double precision limit. Interior densities and tails still
    # approximate continuous actions, without integrating quantization bins.
    lower = (actual == low.float()) & (low > left) & active[..., None]
    upper = (actual == high.float()) & (high < right) & active[..., None]
    side = upper.to(torch.int8) - lower.to(torch.int8)
    limited = side != 0
    stats = dict(
        speed_limited_share=limited[..., 0].float().mean(),
        turn_limited_share=limited[..., 1].float().mean(),
        either_limited_share=limited.any(-1).float().mean(),
        both_limited_share=limited.all(-1).float().mean(),
        disabled_share=(~active).float().mean(),
    )
    if measure_only:
        # No tail scores enter the latent-ratio study, even during warmup.
        return None, stats
    # Never evaluate logit or atanh at a global endpoint, including inactive
    # branches of torch.where. Use the center as a safe, unused placeholder.
    bound = torch.where(lower, low, high)
    interior = torch.where(side != 0, bound, (left + right) / 2)
    threshold = torch.stack(
        (torch.logit(interior[..., 0] / speed), torch.atanh(interior[..., 1] / turn)), -1
    )
    point = torch.where(side == 0, latent.double(), threshold)
    sigma = log_std.double().exp()
    old = _score(mean, point, side, sigma)
    # Each new log score is non-positive. Check the worst possible positive
    # log ratio once per rollout, before exponentiating ratios in float32.
    if (
        not ((sigma > 0) & sigma.isfinite()).all()
        or not old.isfinite().all()
        or (old.sum(-1)[active] < -80).any()
    ):
        raise ValueError("unsafe behavior likelihood")
    return AppliedLogRatio(point, side, sigma, old, active), stats


class _DecisionRecorder:
    """Tap only the collector's sensory and decision calls.

    initial_central_state stays bound to the original policy, so its internal
    rest iterations never count as sampled actions, even on a cache miss.
    """

    def __init__(self, policy):
        self.policy = policy
        self.active = []
        self.means = []

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def sense(self, obs, state):
        # Match the world's pre-step watchdog, before modality or finite masks.
        self.active.append((obs["valid"] > 0).any(-1))
        return self.policy.sense(obs, state)

    def forward_code(self, code, state):
        step = self.policy.forward_code(code, state)
        self.means.append(step.dist.mean.detach().clone())
        return step


class _MotionRecorder:
    """Save the pre-reset value before the next CUDA graph replay reuses the buffer."""

    def __init__(self, world):
        self.world = world
        self.actual = []

    def __getattr__(self, name):
        return getattr(self.world, name)

    def step(self, command):
        result = self.world.step(command)
        self.actual.append(result.final_privileged["agent_velocity"].detach().clone())
        return result


@torch.no_grad()
def collect_applied(collector, steps, *, kickstart, diagnostic_log_std=None):
    policy = collector.policy
    original = collector.worlds
    decisions = _DecisionRecorder(policy)
    taps = [_MotionRecorder(w) for w in original]
    collector.policy, collector.worlds = decisions, taps
    try:
        rollout, metrics = collector.collect_ppo(steps, kickstart=kickstart)
    finally:
        collector.policy, collector.worlds = policy, original
    if (
        len(decisions.means) != steps
        or len(decisions.active) != steps
        or len(taps) != 4
        or any(len(w.actual) != steps for w in taps)
        or rollout.code.shape != (*rollout.latent.shape[:2], 298)
    ):
        raise ValueError("incomplete four-world action trace")
    applied = torch.cat([torch.stack(w.actual) for w in taps], dim=1)
    trace = list(zip(decisions.means, applied, decisions.active, strict=True))
    ratio, stats = applied_ratio(
        rollout,
        trace,
        policy.log_std if diagnostic_log_std is None else diagnostic_log_std,
        policy.contract,
        measure_only=diagnostic_log_std is not None,
    )
    previous = getattr(collector, "applied_previous", None)
    if previous is None:
        previous = torch.zeros_like(applied[0])
    done = rollout.terminated[-1] | rollout.truncated[-1]
    following = torch.where(done[:, None], 0.0, applied[-1])
    speed = policy.contract.v_max
    if not torch.equal(previous, _velocity(rollout.features[0], speed)) or not torch.equal(
        following, _velocity(rollout.last_features, speed)
    ):
        raise ValueError("misaligned action history at rollout boundary")
    collector.applied_previous = following
    return rollout, dict(metrics, **stats), ratio


def update_applied(
    policy,
    critic,
    actor_optimizer,
    critic_optimizer,
    rollout,
    settings,
    *,
    action_log_ratio,
    actor_on,
    kick_lambda,
    micro_batch,
    generator,
    speed_coef=0.0,
    speed_scale_m_s=0.05,
    turn_coef=0.0,
    turn_scale_rad_s=0.5,
    speed_trains_readout=False,
    speed_groups=ppo.SPEED_GROUPS,
    turn_groups=ppo.TURN_GROUPS,
):
    """V3's actor updates, using the frozen V2 replay and GAE.

    This path is only used after critic warmup. It keeps V2's loss, order of
    operations, clipping and early stopping. Only the policy ratio changes.
    """
    n = rollout.code.shape[1]
    if (
        not actor_on
        or speed_trains_readout
        or settings.minibatches < 1
        or n % settings.minibatches
        or type(micro_batch) is not int
        or not 1 <= micro_batch <= n // settings.minibatches
        or not isinstance(action_log_ratio, AppliedLogRatio)
        or (kick_lambda > 0 and rollout.teacher_mean is None)
        or "catchup" in turn_groups
    ):
        raise ValueError("expected the registered fixed-readout V3 actor update")
    minibatch = n // settings.minibatches
    advantages, returns, values = ppo.advantages_and_returns(
        critic, rollout, settings.gamma, settings.gae_lambda
    )
    target = returns * (1.0 - settings.gamma)
    normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    device = rollout.code.device
    auxiliaries = []
    for i, (name, coef, scale, groups, labels) in enumerate(
        (
            ("speed_loss", speed_coef, speed_scale_m_s, speed_groups, rollout.speed_label),
            ("turn_loss", turn_coef, turn_scale_rad_s, turn_groups, rollout.turn_label),
        )
    ):
        if coef:
            if labels is None or rollout.speed_group is None:
                raise ValueError("missing teacher labels")
            group = ppo.group_table(groups, device)[rollout.speed_group.long()]
            auxiliaries.append((i, name, coef, scale, group, labels))
    for _epoch in range(settings.epochs):
        order = torch.randperm(n, generator=generator, device="cpu").to(device)
        metrics = {}
        for rows in order.split(minibatch):
            actor_optimizer.zero_grad(set_to_none=True)
            critic_optimizer.zero_grad(set_to_none=True)
            # Each auxiliary has its own eligible groups. Count over all
            # minibatch rows so a group absent from a part keeps its weight.
            counts = {
                name: ppo.speed_group_counts(group[:, rows])
                for _, name, _, _, group, _ in auxiliaries
            }
            terms = {}
            for part in rows.split(micro_batch):
                weight = len(part) / len(rows)
                residual = critic(rollout.features[:, part]) - target[:, part]
                value = (0.5 * residual.square()).mean()
                _, entropy, means, activity, mode = ppo._actor_replay(
                    policy, rollout, part, speed_readout=False
                )
                log_ratio = action_log_ratio(means, part)
                ratio = log_ratio.exp()
                adv = normalized[:, part]
                clipped = ratio.clamp(1 - settings.clip, 1 + settings.clip)
                surrogate = -torch.minimum(ratio * adv, clipped * adv).mean()
                loss = (
                    settings.value_coef * value
                    + surrogate
                    - settings.entropy_coef * entropy.mean()
                    + settings.activity_coef * activity.mean()
                )
                parts = dict(
                    value_loss=value.detach(),
                    policy_loss=surrogate.detach(),
                    entropy=entropy.detach().mean(),
                    approx_kl=((ratio.detach() - 1) - log_ratio.detach()).mean(),
                    clip_fraction=((ratio.detach() - 1).abs() > settings.clip).float().mean(),
                )
                if kick_lambda > 0:
                    kl = ppo.gaussian_kl(
                        rollout.teacher_mean[:, part],
                        rollout.teacher_log_std,
                        means,
                        policy.log_std,
                    ).mean()
                    loss = loss + kick_lambda * kl
                    parts["kl_teacher"] = kl.detach()
                # Mean losses are weighted by row count. Group losses already
                # sum to the minibatch objective, even with a short final part.
                exact = loss.new_zeros(())
                for i, name, coef, scale, group, labels in auxiliaries:
                    term = ppo.occlusion_speed_term(
                        mode[..., i], labels[:, part], group[:, part], counts[name], scale
                    )
                    exact = exact + coef * term
                    terms[name] = terms.get(name, 0.0) + term.detach()
                (loss * weight + exact).backward()
                for name, v in parts.items():
                    terms[name] = terms.get(name, 0.0) + v * weight
            terms["critic_grad_norm"] = ppo._clip_and_step(critic_optimizer, settings.grad_clip)
            terms["actor_grad_norm"] = ppo._clip_and_step(actor_optimizer, settings.grad_clip)
            if not torch.isfinite(terms["actor_grad_norm"] + terms["critic_grad_norm"]):
                raise ValueError("non-finite applied-action gradient")
            for name, v in terms.items():
                metrics[name] = metrics.get(name, 0.0) + v / settings.minibatches
        if float(metrics["approx_kl"]) > 1.5 * settings.target_kl:
            break
    metrics["explained_variance"] = 1 - (returns - values).var() / returns.var().clamp_min(1e-8)
    metrics["value_mean"] = values.mean()
    metrics["return_mean"] = returns.mean()
    metrics["epochs_run"] = torch.tensor(float(_epoch + 1))
    return metrics
