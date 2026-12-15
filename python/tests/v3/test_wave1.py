"""Registered seed-1 interventions and the timing, cross-fit and checkpoint boundaries."""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.train import ppo
from flytrack_v3 import ppo_wave as wave

from scripts.v3 import circuit_ppo as runner
from scripts.v3 import wave1_eval


@pytest.mark.parametrize("arm", wave.ARMS)
def test_single_variable_and_fixed_identity(arm):
    base = runner.parameters(256, 306)
    args = dict(
        parent="VO2",
        seed=1,
        anchor="vo2",
        every=96,
        offset=0,
        chemical_factor=1.0,
        tau_factor=1.0,
        max_delta=0.25,
        approach_cost=False,
        speed_control=None,
        wave1=arm,
    )
    result = runner.configure_reward(base, SimpleNamespace(**args))
    assert result == wave.configure(runner.parameters(256, 306), arm)
    assert base == runner.parameters(256, 306)
    assert (
        result["occlusion_speed"]["coef"] == 0.1 and not result["occlusion_speed"]["trains_readout"]
    )
    for key, value in dict(
        seed=2,
        parent="RW2",
        anchor="stage1",
        every=48,
        step2="center",
        applied_ratio=True,
        stronger_speed_guidance=True,
        approach_cost=True,
        small_exploration=True,
        tau_factor=3,
        offset=1,
        speed_control=["a", "b"],
    ).items():
        with pytest.raises(ValueError):
            runner.configure_reward(base, SimpleNamespace(**dict(args, **{key: value})))


@pytest.mark.parametrize(
    "arm,number,last",
    [("r64", 153, 64), ("r128", 77, 64), ("advisor", 306, 32), ("heading", 306, 32)],
)
def test_sample_budget_and_schedule_are_exact(arm, number, last):
    base = runner.parameters(256, 306)
    cfg = wave.configure(base, arm)
    assert cfg["updates"] == number
    samples = actor = critic = warm = 0
    totals = [0.0, 0.0, 0.0]
    for u in range(number):
        local = wave.update_config(cfg, u)
        current = wave.plan(cfg, u)
        n = local["minibatches"] * local["epochs"]
        assert local["micro_batch"] * local["rollout_steps"] == 4096
        assert local["micro_batch"] * local["minibatches"] == 1024
        samples += local["rollout_steps"] * 1024
        if not current.actor_on:
            warm += local["rollout_steps"] * 1024
        actor += n * current.actor_on
        critic += n
        assert samples == wave.units(cfg, u + 1) * 32768
        for j, k in enumerate(["actor_lr", "critic_lr", "kick_lambda"]):
            totals[j] += n * getattr(current, k)
    assert (samples, warm, actor, critic) == (10027008, 655360, 9152, 9792)
    assert local["rollout_steps"] == last
    expected = [
        sum(getattr(ppo.schedule(u, base), k) * 32 for u in range(306))
        for k in ["actor_lr", "critic_lr", "kick_lambda"]
    ]
    assert totals == pytest.approx(expected, rel=1e-12)
    for unit in [20, 96, 192, 288, 306]:
        assert wave.units(cfg, wave.count(cfg, unit)) == unit
    with pytest.raises(ValueError):
        wave.update_config(cfg, number)
    if arm in ("r64", "r128"):
        with pytest.raises(ValueError):
            wave.count(cfg, 305)


@pytest.mark.parametrize("arm", ["r64", "r128"])
def test_tail_history_rejects_forged_counts(arm):
    cfg = wave.configure(runner.parameters(256, 306), arm)
    n = cfg["updates"]
    records = []
    for u in range(n):
        s = wave.plan(cfg, u)
        records.append(
            dict(
                update=u + 1,
                env_steps=wave.units(cfg, u + 1) * 32768,
                actor_lr=s.actor_lr,
                critic_lr=s.critic_lr,
                kick_lambda=s.kick_lambda,
                epochs_run=4,
            )
        )
    records[-1].update(checkpoint_approx_kl=0.0, checkpoint_kl_samples=65536)
    assert runner.check_history(records, cfg, n) == (9152, 9792)
    for key, wrong in (
        ("env_steps", 10027007),
        ("checkpoint_kl_samples", 131072),
        ("actor_lr", 0.0),
    ):
        with pytest.raises(ValueError):
            runner.check_history([*records[:-1], dict(records[-1], **{key: wrong})], cfg, n)
    with pytest.raises(ValueError):
        runner.check_history(records, dict(cfg, minibatches=8), n)


def test_heading_cost_is_symmetric_bounded_and_avoids_walls_visible_and_catchup():
    theta = torch.deg2rad(
        torch.tensor([0, 14, 15, 30, 45, 90, 180, 181, 180, 180.0], dtype=torch.double)
    )
    group = torch.tensor([1, 1, 2, 3, 1, 2, 3, 1, 4, 0])
    expected = torch.tensor(
        [0.0, 0.0, 0.0, 0.02, 0.04, 0.04 + 0.04 / 3, 0.08, 0.08, 0.0, 0.0], dtype=torch.double
    )
    for sign in [-1, 1]:
        torch.testing.assert_close(wave.heading_cost(sign * theta, group), expected)
    with pytest.raises(ValueError):
        wave.heading_cost(theta * float("nan"), group)


@dataclass
class Batch:
    features: torch.Tensor
    reward: torch.Tensor
    speed_group: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor


def test_first_action_uses_post_physics_terminal_bearing_and_releases_taps():
    class World:
        def __init__(self):
            self.buf = torch.zeros(1)

        def step(self, a):
            self.buf.fill_(a)
            return SimpleNamespace(info={"bearing_rad": self.buf})

    class Collector:
        def __init__(self):
            self.worlds = [World() for _ in range(4)]

        def collect_ppo(self, steps, kickstart):
            for i in range(steps):
                for item in self.worlds:
                    item.step(torch.pi if i == 0 else 0)
            return batch, dict(reward_per_step=0.0)

    f = torch.zeros(2, 4, 24)
    f[..., 16] = 1
    flags = torch.zeros(2, 4, dtype=torch.bool)
    batch = Batch(f, torch.zeros(2, 4), torch.ones(2, 4), ~flags, flags)
    c = Collector()
    previous = c.worlds
    result, stats = wave.collect_heading(c, 2, kickstart=False)
    assert result.reward[0].tolist() == pytest.approx([-0.08] * 4) and not result.reward[1].any()
    assert not batch.reward.any() and c.worlds is previous
    wave.validate_metrics({k: float(v) for k, v in stats.items()}, "heading", False)
    batch = replace(batch, terminated=flags)
    with pytest.raises(ValueError, match="disagree"):
        wave.collect_heading(c, 2, kickstart=True)
    assert c.worlds is previous
    batch.features[1, :, 3] = -1
    wave.collect_heading(c, 2, kickstart=False)
    batch.features[0, :, 16] = 0.0
    with pytest.raises(ValueError, match="visible"):
        wave.collect_heading(c, 2, kickstart=False)


def test_crossfit_holds_whole_columns_out():
    code = torch.zeros(3, 8, 298)
    code[:, :, 2] = torch.arange(3.0)[:, None]
    y = code[:, :, 2] * 0.1 + 0.07
    mask = torch.ones_like(y, dtype=torch.bool)
    pred, ok = wave.crossfit(code, y, mask)
    assert ok.all() and float((pred - y).abs().max()) < 0.002
    y[:, ::2] += 20
    shifted, _ = wave.crossfit(code, y, mask)
    torch.testing.assert_close(pred[:, ::2], shifted[:, ::2], rtol=0, atol=0)
    torch.testing.assert_close(shifted[:, 1::2] - pred[:, 1::2], torch.full((3, 4), 20.0))
    with pytest.raises(ValueError):
        wave.crossfit(code, y.requires_grad_(), mask)


def test_advisor_agreement_and_conflict_are_detached_and_have_complementary_weights():
    code = torch.zeros(3, 8, 298)
    code[..., 296:] = 1
    code[..., 289] = 0.5
    code[:, ::2, 292] = 1
    code[:, 1::2, 293] = 1
    group = torch.tensor([[1, 2, 3, 3, 4, 4, 0, 0]] * 3)
    label = torch.zeros_like(group, dtype=torch.float)
    batch = SimpleNamespace(code=code, speed_label=label, turn_label=label, speed_group=group)
    (speed, turn, rl), stats = wave.advisor(batch)
    wave.validate_metrics({k: float(x) for k, x in stats.items()}, "advisor", True)
    assert stats["advisor_aligned_n"] == 3 and stats["advisor_conflict_n"] == 3
    assert not any(x.requires_grad for x in (speed, turn, rl))
    assert speed[0].tolist() == [1.5, 1.0, 1.5, 1.5, 1.5, 1.5, 1.0, 1.0]
    assert turn[0].tolist() == [1.5, 1.0, 1.5, 1.5, 1.0, 1.0, 1.0, 1.0]
    torch.testing.assert_close(speed + rl, torch.full_like(rl, 2.0))
    code[:, :, 297] = 0
    assert not wave.cue_agreement(code, group)[0].any()
    group.zero_()
    neutral, metrics = wave.advisor(batch)
    assert all(v.eq(1.0).all() for v in neutral)
    assert all(v == 0 for v in metrics.values())
    with pytest.raises(ValueError):
        wave.validate_metrics(metrics, "heading", True)


def test_weighted_term_retains_group_denominators_and_no_privileged_gradient():
    m = torch.tensor([0.1, 0.2, 0.15, 0.19, 0.18], requires_grad=True)
    y = torch.full_like(m, 0.1)
    g = torch.tensor([1, 1, 0, 2, 4])
    counts = ppo.speed_group_counts(g)
    ones = torch.ones_like(y)
    baseline = ppo.occlusion_speed_term(m, y, g, counts, 0.05)
    torch.testing.assert_close(wave.weighted_term(m, y, g, counts, 0.05, ones), baseline)
    new = wave.weighted_term(m, y, g, counts, 0.05, ones * 1.25)
    torch.testing.assert_close(new, baseline * 1.25)
    new.backward()
    assert m.grad[2] == 0 and m.grad[3] > 0
    with pytest.raises(ValueError):
        wave.weighted_term(m, y, g, counts, 0.05, ones.requires_grad_())


def test_unseen_block_and_warmup_are_separate():
    assert wave.HOLDOUT == 76300 and len(wave1_eval.PANELS[wave.HOLDOUT]) == 4
    assert sum(len(v) for v in wave1_eval.PANELS.values()) * 256 == 3584
    with pytest.raises(ValueError):
        wave1_eval.check_arm(None, "r64", "a" * 40)
    with pytest.raises(ValueError):
        wave1_eval.check_arm({"identity": {"algorithm": runner.ALGORITHM}}, "advisor", "a" * 40)


def test_advisor_update_uses_both_axes_without_affecting_critic_or_rollout(monkeypatch):
    from flytrack_v2.interfaces import ActionDistribution
    from flytrack_v3.ppo_guidance import guided_update

    g = torch.Generator().manual_seed(135)
    n = 8
    z = torch.randn(4, n, 2, generator=g)
    zeros = torch.zeros_like(z)
    x = torch.randn(4, n, 298, generator=g)
    x[..., 294:] = 1.0
    groups = torch.tensor([[1, 1, 2, 2, 3, 3, 4, 4]] * 4, dtype=torch.uint8)

    def replay(p, r, rows, *, speed_readout):
        assert not speed_readout
        means = p.mean.expand(4, len(rows), 2)
        dist = ActionDistribution(means, p.log_std, 0.5, 1.5)
        return dist.log_prob(r.latent[:, rows]), dist.entropy(), means, dist.entropy(), dist.mode()

    monkeypatch.setattr(ppo, "_actor_replay", replay)
    b = ppo.Rollout(
        code=x,
        latent=z,
        logp=ActionDistribution(zeros, torch.zeros(2), 0.5, 1.5).log_prob(z),
        features=torch.randn(4, n, 24, generator=g),
        reward=torch.randn(4, n, generator=g),
        terminated=torch.zeros(4, n, dtype=torch.bool),
        truncated=torch.zeros(4, n, dtype=torch.bool),
        final_features=torch.zeros(4, n, 24),
        last_features=torch.zeros(n, 24),
        central=torch.zeros(n, 2),
        initial=torch.zeros(1, 2),
        speed_label=torch.rand(4, n, generator=g) * 0.5,
        turn_label=torch.randn(4, n, generator=g),
        speed_group=groups,
    )

    def run(guide):
        p = SimpleNamespace(mean=torch.nn.Parameter(torch.zeros(2)), log_std=torch.zeros(2))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            c = ppo.Critic(24, [4])
        kwargs = dict(
            actor_on=True,
            kick_lambda=0.0,
            micro_batch=4,
            generator=torch.Generator().manual_seed(11),
            speed_coef=0.1,
            speed_scale_m_s=0.05,
            turn_coef=0.2,
            turn_scale_rad_s=0.5,
            speed_trains_readout=False,
            speed_groups=ppo.SPEED_GROUPS,
            turn_groups=ppo.TURN_GROUPS,
        )
        if guide:
            kwargs.update(objective="advisor", tags=torch.tensor([[0, 1, 1], [1, 1, 1]] * 4))
        result = (guided_update if guide else ppo.ppo_update)(
            p,
            c,
            torch.optim.Adam([p.mean], lr=0.0003),
            torch.optim.Adam(c.parameters()),
            b,
            ppo.PPOSettings(epochs=2, minibatches=2),
            **kwargs,
        )
        return c.state_dict(), p.mean.detach(), result

    old = run(False)
    _, stats = wave.advisor(b)
    # Training-only weights have no input from the critic or the reward.
    changed = replace(
        b, reward=b.reward + 17, features=-b.features, final_features=b.final_features + 100
    )
    torch.testing.assert_close(stats, wave.advisor(changed)[1], rtol=0, atol=0)
    new = run(True)
    torch.testing.assert_close(old[0], new[0], rtol=0, atol=0)
    assert not torch.equal(old[1], new[1])
    assert new[2]["advisor_turn_support"] == 24 and new[2]["advisor_speed_support"] == 32
    assert b.code is x and b.speed_group is groups
    wave.validate_metrics({k: float(v) for k, v in new[2].items()}, "advisor", True)
