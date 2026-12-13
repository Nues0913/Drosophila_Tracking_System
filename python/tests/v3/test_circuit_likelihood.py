"""The applied-action objective is a loss on outputs of the same recurrent actor."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.interfaces import ActionDistribution
from flytrack_v2.train import ppo
from flytrack_v3.ppo_likelihood import applied_ratio, check_shares, collect_applied, update_applied


def sample(z, previous=None, active=None, center=None, device="cpu"):
    latent = torch.tensor([z], dtype=torch.float32, device=device)
    mean = torch.zeros_like(latent) if center is None else torch.tensor([center], device=device)
    std = torch.zeros(2, device=device)
    n = len(z)
    live = torch.tensor([active if active is not None else [True] * n], device=device)
    prev = torch.tensor([previous or [[0.25, 0.0]] * n], device=device)
    contract = SensorContractV2()
    dist = ActionDistribution(mean, std, contract.v_max, contract.omega_max)
    change = (dist.squash(latent).double() - prev.double()).clamp(
        min=latent.new_tensor([-0.05, -0.15], dtype=torch.double),
        max=latent.new_tensor([0.05, 0.15], dtype=torch.double),
    )
    actual = torch.where(live[..., None], prev.double() + change, 0.0).float()
    f = torch.zeros(1, n, 24, device=device)
    f[..., 7] = prev[..., 0] / contract.v_max
    f[..., 8] = prev[..., 1]
    row = SimpleNamespace(latent=latent, logp=dist.log_prob(latent), features=f.requires_grad_())
    return row, [(mean[0], actual[0], live[0])], std, contract


def test_each_tail_has_one_probability_and_one_gradient():
    data = sample([[-1, -0.5], [-4, -3], [1, 2], [2, 1]])
    ratio, stats = applied_ratio(*data)
    assert stats["both_limited_share"] == 1
    assert ratio.side.tolist() == [[[-1, -1], [-1, -1], [1, 1], [1, 1]]]
    rows = torch.tensor([3, 0, 2, 1])
    current = torch.tensor([[[0.2, -0.4]] * 4], requires_grad=True)
    value = ratio(current, rows)
    assert torch.equal(value[:, :2], value[:, 2:])

    def log_cdf(x):
        return math.log(0.5 * math.erfc(-x / math.sqrt(2)))

    for i, sign in enumerate((1, -1, 1, -1)):
        expected = sum(
            log_cdf(sign * loc - bound) - log_cdf(-bound)
            for loc, bound in ((0.2, math.log(1.5)), (-0.4, math.atanh(0.1)))
        )
        assert value[0, i].item() == pytest.approx(expected, abs=1e-6)
    value.sum().backward()
    assert torch.equal(current.grad[:, :2], current.grad[:, 2:])
    assert (current.grad[0, 0] > 0).all() and (current.grad[0, 1] < 0).all()
    assert data[0].features.grad is None
    assert all(not x.requires_grad for x in vars(ratio).values())


def test_inside_bounds_the_original_log_ratio_and_gradient_are_preserved():
    row, trace, sigma, contract = sample([[0.1, -0.04], [0.0, 0.0]])
    ratio, stats = applied_ratio(row, trace, sigma, contract)
    assert stats["either_limited_share"] == 0
    new = torch.tensor([[[0.1, 0.2], [-0.3, 0.4]]], requires_grad=True)
    ordinary = ActionDistribution(new, sigma, 0.5, 1.5).log_prob(row.latent) - row.logp
    actual = ratio(new, torch.arange(2))
    torch.testing.assert_close(actual, ordinary)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), new)[0], torch.autograd.grad(ordinary.sum(), new)[0]
    )


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_endpoints_deep_tails_and_forced_stop_have_finite_gradients(device):
    row, trace, std, contract = sample(
        [[2, 2], [-2, -2], [-1, 1], [1, -1], [-2, 2]],
        previous=[[0.0, -1.5], [0.5, 1.5], [0.0, 1.5], [0.5, -1.5], [0.25, 0.0]],
        active=[True, True, True, True, False],
        device=device,
    )
    ratio, stats = applied_ratio(row, trace, std, contract)
    check_shares(stats, True)
    assert stats["disabled_share"].item() == pytest.approx(0.2)
    assert ratio.point.isfinite().all()
    current = torch.tensor(
        [[[-80.0, -80.0], [80.0, 80.0], [1.0, 1.0], [-1.0, -1.0], [4.0, 3.0]]],
        device=device,
        requires_grad=True,
    )
    result = ratio(current, torch.arange(5, device=device))
    assert result[0, 4] == 0 and result[0, 0] < -5000
    assert result.isfinite().all() and result.exp().isfinite().all()
    result.sum().backward()
    assert current.grad.isfinite().all() and (current.grad[0, 4] == 0).all()
    assert (current.grad[0, 0] > 70).all() and (current.grad[0, 1] < -70).all()


def test_reject_changed_scale_limits_impossible_motion_and_unsafe_reference():
    r, trace, std, c = sample([[1, 2]])
    with pytest.raises(ValueError, match="frozen"):
        applied_ratio(r, trace, std.clone().requires_grad_(), c)
    with pytest.raises(ValueError, match="limits"):
        applied_ratio(r, trace, std, replace(c, angular_accel_max=8))
    r.logp.add_(0.1)
    with pytest.raises(ValueError, match="probabilities"):
        applied_ratio(r, trace, std, c)
    r, trace, std, c = sample([[1, 2]])
    trace[0][1].zero_()
    with pytest.raises(ValueError, match="pre-reset"):
        applied_ratio(r, trace, std, c)
    with pytest.raises(ValueError, match="unsafe"):
        applied_ratio(*sample([[0.0, 0.0]], center=[[26.0, 0.0]]))
    with pytest.raises(ValueError):
        applied_ratio(*sample([[float("nan"), 0.0]]))


def test_finite_inverse_limits_next_to_zero_and_full_speed():
    lower = float(torch.nextafter(torch.tensor(0.05), torch.tensor(1.0)))
    upper = float(torch.nextafter(torch.tensor(0.45), torch.tensor(0.0)))
    angle = float(torch.nextafter(torch.tensor(1.35), torch.tensor(0.0)))
    z = [[-100.0, -100.0], [100.0, 100.0]]
    ratio, _ = applied_ratio(*sample(z, [[lower, -angle], [upper, angle]], center=z))
    assert ratio.side.tolist() == [[[-1, -1], [1, 1]]]
    assert torch.isfinite(ratio.point).all()
    current = torch.zeros((1, 2, 2), requires_grad=True)
    score = ratio(current, torch.arange(2))
    score.sum().backward()
    assert score.isfinite().all() and current.grad.isfinite().all()
    assert (current.grad[0, 0] < 0).all() and (current.grad[0, 1] > 0).all()


def test_pre_reset_motion_never_becomes_an_initial_action():
    row, trace, std, c = sample([[1.0, -1.0], [-1.0, 1.0]])
    for key in ("latent", "logp", "features"):
        setattr(row, key, torch.cat([getattr(row, key)] * 2))
    row.terminated = torch.tensor([[True, False], [False, False]])
    row.truncated = torch.tensor([[False, True], [False, False]])
    applied_ratio(row, trace * 2, std, c)
    row.terminated[0, 0] = False
    with pytest.raises(ValueError, match="misaligned"):
        applied_ratio(row, trace * 2, std, c)


def test_training_trace_is_separate_from_the_unmodified_rollout():
    row, trace, std, contract = sample([[0.2, 0.5], [-1, 0]] * 2)
    row.code = torch.ones(1, 4, 298)

    class World:
        def step(self, velocity):
            return SimpleNamespace(final_privileged={"agent_velocity": velocity})

    class Collector:
        policy = SimpleNamespace(log_std=std, contract=contract, readout=torch.nn.Identity())
        worlds = [World() for _ in range(4)]

        def collect_ppo(self, steps, *, kickstart):
            means, actual, _ = trace[0]
            assert self.policy.readout(means) is means
            for world, v in zip(self.worlds, actual.split(1), strict=True):
                world.step(v)
            assert steps == 1 and kickstart
            return row, {"reward_per_step": 1.2}

    original = {k: t.detach().clone() for k, t in vars(row).items()}
    collector = Collector()
    new, metrics, ratio = collect_applied(collector, 1, kickstart=True)
    with pytest.raises(AssertionError):
        collect_applied(collector, 1, kickstart=False)
    assert collector.worlds is Collector.worlds and not collector.policy.readout._forward_hooks
    assert new is row and metrics["reward_per_step"] == 1.2
    assert set(vars(new)) == set(original)
    assert all(torch.equal(getattr(new, k), v) for k, v in original.items())
    assert ratio(torch.zeros((1, 2, 2)), torch.tensor([0, 3])).eq(0).all()
    check_shares(metrics, True)
    for extra in (dict(both_limited_share=0.5), dict(disabled_share=0.2)):
        with pytest.raises(ValueError):
            check_shares(dict(metrics, **extra), True)
    with pytest.raises(ValueError):
        check_shares(metrics, False)


def test_ppo_step_groups_identical_physical_actions_only_when_enabled(monkeypatch):
    # Synthetic Gaussian means isolate the optimizer's score term. In both
    # trials the world applies exactly the same two actions and rewards.
    def replay(mean, batch, rows, **kwargs):
        mu = mean.expand(1, len(rows), 2)
        dist = ActionDistribution(mu, torch.zeros(2), 0.5, 1.5)
        score = dist.log_prob(batch.latent[:, rows])
        return score, dist.entropy(), mu, torch.zeros_like(score), dist.mode()

    monkeypatch.setattr(ppo, "_actor_replay", replay)

    def step(z, applied):
        row, trace, std, contract = sample([z, [-v for v in z]])
        ratio, _ = applied_ratio(row, trace, std, contract)
        batch = ppo.Rollout(
            code=torch.zeros(1, 2, 298),
            latent=row.latent,
            logp=row.logp,
            features=row.features.detach(),
            reward=torch.tensor([[1.0, -1.0]]),
            terminated=torch.ones(1, 2, dtype=torch.bool),
            truncated=torch.zeros(1, 2, dtype=torch.bool),
            final_features=torch.zeros(1, 2, 24),
            last_features=torch.zeros(2, 24),
            central=torch.zeros(2, 1),
            initial=torch.zeros(1, 1),
        )
        mean = torch.nn.Parameter(torch.zeros(2))
        # PPO expects a critic returning one scalar per row.
        critic = ppo.Critic(24, [2])
        for param in critic.parameters():
            torch.nn.init.zeros_(param)
        update = update_applied if applied else ppo.ppo_update
        update(
            mean,
            critic,
            torch.optim.SGD([mean], lr=0.05),
            torch.optim.SGD(critic.parameters(), lr=0.05),
            batch,
            ppo.PPOSettings(epochs=1, minibatches=1, grad_clip=100),
            actor_on=True,
            kick_lambda=0,
            micro_batch=2,
            generator=torch.Generator().manual_seed(2),
            **({"action_log_ratio": ratio} if applied else {}),
        )
        return mean.detach()

    a, b = [1.0, 1.0], [2.0, 3.0]
    update = step(a, True)
    assert (update > 0).all() and torch.equal(update, step(b, True))
    assert not torch.equal(step(a, False), step(b, False))


def test_unlimited_interior_matches_original_ppo_with_all_auxiliaries(monkeypatch):
    """All draws are inside the physical interval. Train on identical shuffled rows."""
    data, trace, std, contract = sample([[-0.14 + i * 0.04, (-1) ** i * 0.04] for i in range(8)])
    ratio, stats = applied_ratio(data, trace, std, contract)
    assert stats["either_limited_share"] == 0
    batch = ppo.Rollout(
        code=torch.zeros(1, 8, 298),
        latent=data.latent,
        logp=data.logp,
        features=data.features.detach(),
        reward=torch.linspace(-0.5, 0.7, 8)[None],
        terminated=torch.ones(1, 8, dtype=torch.bool),
        truncated=torch.zeros(1, 8, dtype=torch.bool),
        final_features=torch.zeros(1, 8, 24),
        last_features=torch.zeros(8, 24),
        central=torch.zeros(8, 1),
        initial=torch.zeros(1, 1),
        teacher_mean=torch.full((1, 8, 2), 0.07),
        teacher_log_std=std,
        speed_group=torch.tensor([[0, 1, 2, 3, 4, 4, 3, 1]], dtype=torch.uint8),
        speed_label=torch.linspace(0.1, 0.3, 8)[None],
        turn_label=torch.linspace(-1.0, 0.5, 8)[None],
    )

    def replay(policy, sample, rows, *, speed_readout):
        assert not speed_readout
        mean = policy.mean.expand(1, len(rows), 2)
        dist = ActionDistribution(mean, policy.log_std, 0.5, 1.5)
        lp = dist.log_prob(sample.latent[:, rows])
        return lp, dist.entropy(), mean, mean.square().sum(-1), dist.mode()

    monkeypatch.setattr(ppo, "_actor_replay", replay)

    def train(applied):
        mean = torch.nn.Parameter(torch.zeros(2))
        policy = SimpleNamespace(mean=mean, log_std=std)
        critic = ppo.Critic(24, [2])
        for p in critic.parameters():
            torch.nn.init.constant_(p, 0.03)
        update = update_applied if applied else ppo.ppo_update
        metrics = update(
            policy,
            critic,
            torch.optim.SGD([mean], lr=0.01),
            torch.optim.SGD(critic.parameters(), lr=0.01),
            batch,
            ppo.PPOSettings(epochs=4, minibatches=2),
            actor_on=True,
            kick_lambda=0.4,
            generator=torch.Generator().manual_seed(125),
            micro_batch=4,
            speed_coef=0.02,
            turn_coef=0.2,
            speed_trains_readout=False,
            **({"action_log_ratio": ratio} if applied else {}),
        )
        return mean.detach(), critic.state_dict(), metrics

    raw = train(False)
    applied = train(True)
    assert {"speed_loss", "turn_loss", "kl_teacher"} <= set(applied[2])
    torch.testing.assert_close(applied, raw, atol=2e-6, rtol=2e-6)
