"""Step 2 holds the student, GAE, minibatch schedule and teacher groups fixed."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.interfaces import ActionDistribution
from flytrack_v2.train import ppo
from flytrack_v3 import ppo_guidance as guidance

from scripts.v3 import circuit_ppo as runner


def config(arm):
    args = dict(
        parent="VO2",
        seed=1,
        anchor="vo2",
        every=48,
        offset=0,
        chemical_factor=1.0,
        tau_factor=1.0,
        max_delta=0.25,
        approach_cost=False,
        speed_control=None,
        step2=arm,
    )
    cfg = runner.parameters(256, 306)
    return cfg, args


@pytest.mark.parametrize("arm", guidance.ARMS)
def test_configuration_is_one_step_from_a3_and_disjoint(arm):
    base, args = config(arm)
    orig = deepcopy(base)
    result = runner.configure_reward(base, SimpleNamespace(**args))
    assert base == orig
    assert guidance.check_guidance(result, orig) == arm
    expected = runner.configure_reward(
        base, SimpleNamespace(**dict(args, step2=None, stronger_speed_guidance=True))
    )
    assert result == dict(expected, step2=guidance.recipe(arm))
    for key, value in (
        ("stronger_speed_guidance", True),
        ("small_exploration", True),
        ("approach_cost", True),
        ("applied_ratio", True),
        ("parent", "RW2"),
        ("anchor", "stage1"),
        ("every", 96),
        ("seed", 2),
        ("tau_factor", 3),
        ("speed_control", ("a", "b")),
        ("step2", "unregistered"),
    ):
        with pytest.raises(ValueError):
            runner.configure_reward(base, SimpleNamespace(**dict(args, **{key: value})))
    for obj in [
        dict(result, step2=dict(result["step2"], version=3)),
        dict(result, actor_lr=1.0),
        dict(result, occlusion_speed=orig["occlusion_speed"]),
    ]:
        with pytest.raises(ValueError):
            guidance.check_guidance(obj, orig)


def term(arm, groups, v, y, world, valid=None):
    group = torch.tensor([groups], dtype=torch.uint8)
    values = torch.tensor([v], dtype=torch.double, requires_grad=True)
    mode = torch.stack((values, values), dim=-1)
    teacher = torch.tensor([y], dtype=torch.double)
    wind = (
        torch.ones_like(group, dtype=torch.bool)
        if valid is None
        else torch.tensor([valid], dtype=torch.bool)
    )
    counts = ppo.speed_group_counts(group)
    counts[-1] = 0
    loss, stat = guidance.auxiliary(
        arm, mode, teacher, teacher, group, torch.tensor(world), wind, counts
    )
    loss.backward()
    return loss.item(), stat.tolist(), values.grad[0]


def test_wind_keeps_full_denominators_and_ignores_walls_catchup_lost_and_puff():
    # Group counts are 3 strong, 2 weak, 1 lost. Only one wind member in each
    # present group is eligible. Keep all three groups in the outer denominator.
    loss, stat, grad = term(
        "turn",
        [0, 1, 1, 1, 2, 2, 3, 4],
        [0.5] * 8,
        [0.0] * 8,
        [1, 0, 1, 1, 1, 0, 1, 1],
        [1, 1, 0, 1, 1, 1, 1, 1],
    )
    assert stat == [1, 0, 1, 2]
    assert loss == pytest.approx(0.2 * (0.5 / 3 + 0.5 / 2) / 3)
    assert grad.nonzero().flatten().tolist() == [3, 4]
    assert grad[3] == pytest.approx(0.2 * 2 / 9)
    assert grad[4] == pytest.approx(0.2 * 2 / 6)


def test_center_is_loss_on_the_batch_mean_not_individual_speeds():
    loss, stat, grad = term(
        "center", [1, 2, 3, 4, 0], [0.1, 0.2, 0.3, 0.5, 0.5], [0.0] * 5, [0, 0, 1, 1, 1]
    )
    assert loss == pytest.approx(0)
    assert stat == [1, 1, 1, 3]
    assert grad.abs().max() < 1.0e-12
    loss, _, grad = term(
        "center", [1, 2, 3, 4, 0], [0.3, 0.3, 0.3, 0.5, 0.5], [0.0] * 5, [0, 0, 1, 1, 1]
    )
    assert loss == pytest.approx(0.05 * 1.5)
    assert grad.tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0, 0])


def test_gap_never_pairs_across_worlds_and_normalizes_complete_worlds():
    g = [1, 2, 3, 1, 1, 2, 0, 4]
    w = [0, 0, 0, 1, 1, 1, 1, 1]
    v = [0.15, 0.20, 0.0, 0.22, 0.18, 0.20, 0.5, 0.5]
    teacher = [0.1, 0.2, 0, 0.18, 0.22, 0.2, 0, 0]
    loss, stat, grad = term("gap", g, v, teacher, w)
    assert loss == pytest.approx(0.05 * 0.5 / 2)
    assert stat == [1, 1, 1, 5]
    assert grad.tolist() == pytest.approx([0.5, -0.5, 0, 0, 0, 0, 0, 0])
    shifted = term("gap", g, [x + 0.05 for x in v], teacher, w)
    assert shifted[0] == pytest.approx(loss)
    g[5] = 1
    assert term("gap", g, v, teacher, w)[:2] == (pytest.approx(loss * 2), [1, 1, 0, 2])
    g[0] = 2
    loss, stat, grad = term("gap", g, v, teacher, w)
    assert loss == 0 and stat == [0, 0, 0, 0] and not grad.any()


@pytest.mark.parametrize("arm", guidance.ARMS)
def test_empty_objectives_are_exactly_zero(arm):
    loss, stat, grad = term(arm, [0, 4], [0.24, 0.21], [0.1, 0.13], [0, 1])
    assert loss == 0 and stat == [0] * 4 and not grad.any()


def test_coverage_rejects_warmup_leaks_and_impossible_counts():
    cfg, _ = config("turn")
    warm = ppo.schedule(19, cfg)
    actor = ppo.schedule(20, cfg)
    d = dict(
        epochs_run=4.0,
        step2_batches=3.0,
        step2_puff=0.0,
        step2_wind=3.0,
        step2_samples=6.0,
        step2_loss=0.01,
    )
    guidance.check_metrics(d, "turn", actor, cfg)
    guidance.check_metrics({}, "center", warm, cfg)
    for row, name, schedule in [
        (d, "turn", warm),
        (d, None, actor),
        ({}, "gap", actor),
        (dict(d, step2_puff=1.0), "turn", actor),
        (dict(d, step2_wind=0.5), "center", actor),
        (dict(d, step2_samples=5.0), "gap", actor),
        (dict(d, step2_loss=float("nan")), "gap", actor),
    ]:
        with pytest.raises(ValueError):
            guidance.check_metrics(row, name, schedule, cfg)


@pytest.mark.parametrize("arm", guidance.ARMS)
def test_empty_treatment_is_bitwise_identical_to_frozen_ppo(monkeypatch, arm):
    n = 8
    g = torch.Generator().manual_seed(2)
    lat = torch.randn(2, n, 2, generator=g)
    b = ppo.Rollout(
        code=torch.zeros(2, n, 298),
        latent=lat,
        logp=ActionDistribution(torch.zeros_like(lat), torch.zeros(2), 0.5, 1.5).log_prob(lat),
        features=torch.randn(2, n, 24, generator=g),
        reward=torch.randn(2, n, generator=g),
        terminated=torch.ones(2, n, dtype=torch.bool),
        truncated=torch.zeros(2, n, dtype=torch.bool),
        final_features=torch.zeros(2, n, 24),
        last_features=torch.zeros(n, 24),
        central=torch.zeros(n, 1),
        initial=torch.zeros(1, 1),
        teacher_mean=torch.full_like(lat, 0.02),
        teacher_log_std=torch.zeros(2),
        speed_group=torch.tensor([[0, 4, 4, 0, 4, 0, 0, 4]] * 2, dtype=torch.uint8),
        speed_label=torch.rand(2, n, generator=g),
        turn_label=torch.rand(2, n, generator=g),
    )

    def replay(p, r, rows, *, speed_readout):
        assert not speed_readout
        mu = p.mean.expand(2, len(rows), 2)
        dist = ActionDistribution(mu, p.log_std, 0.5, 1.5)
        val = dist.log_prob(r.latent[:, rows])
        return val, dist.entropy(), mu, torch.ones_like(val), dist.mode()

    monkeypatch.setattr(ppo, "_actor_replay", replay)

    def step(treatment):
        p = SimpleNamespace(mean=torch.nn.Parameter(torch.zeros(2)), log_std=torch.zeros(2))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            c = ppo.Critic(24, [4])
        kwargs = dict(
            actor_on=True,
            kick_lambda=0.2,
            micro_batch=4,
            generator=torch.Generator().manual_seed(31),
            speed_coef=0.1,
            speed_scale_m_s=0.05,
            turn_coef=0.2,
            turn_scale_rad_s=0.5,
            speed_trains_readout=False,
            speed_groups=ppo.SPEED_GROUPS,
            turn_groups=ppo.TURN_GROUPS,
        )
        if treatment:
            kwargs.update(objective=arm, tags=torch.tensor([[0, 0, 0], [1, 0, 0]] * 4))
        update = guidance.guided_update if treatment else ppo.ppo_update
        result = update(
            p,
            c,
            torch.optim.Adam([p.mean], lr=0.002),
            torch.optim.Adam(c.parameters(), lr=0.001),
            b,
            ppo.PPOSettings(epochs=3, minibatches=2),
            **kwargs,
        )
        if treatment:
            for key in guidance.FIELDS:
                assert result.pop(key) == 0
        return p.mean.detach(), c.state_dict(), result

    torch.testing.assert_close(step(False), step(True), atol=0, rtol=0)


@pytest.mark.slow
def test_guidance_is_outside_real_recurrent_actor_and_restores_state():
    from flytrack_v2.model import build_policy
    from flytrack_v2.train.config import read_yaml
    from flytrack_v3.circuit import PLASTIC, frozen_fingerprint

    settings = read_yaml(runner.RECIPE)["stage1"]
    base = {k.removeprefix("model."): v for k, v in settings.items() if k.startswith("model.")}
    policy = build_policy("VO2", base).eval().requires_grad_(False)
    teacher = build_policy("VO2", base).eval().requires_grad_(False)
    cfg = runner.parameters(20, 48, epochs=1, minibatches=1)
    cfg.update(envs_per_instance=1, rows=4, rollout_steps=2, micro_batch=4)
    cfg["occlusion_speed"]["coef"] = 0.1
    collector = runner.PPOCollector(policy, teacher, cfg, 1234, torch.device("cpu"))
    params = [v.requires_grad_() for k, v in policy.named_parameters() if k in PLASTIC]
    learner = SimpleNamespace(
        p=policy,
        optimizer=torch.optim.Adam(params, lr=cfg["actor_lr"]),
        cfg=SimpleNamespace(lr=cfg["actor_lr"]),
        project=policy.project_plastic_,
    )
    runner.restrict(learner)
    critic = ppo.Critic(24, [4])
    co = torch.optim.Adam(critic.parameters())
    rng = torch.Generator().manual_seed(11)
    frozen = frozen_fingerprint(policy)
    observed = collector.obs["valid"][:, -1].clone()
    for u, arm in enumerate(("turn", "turn", "center", "gap"), 19):
        cfg["step2"] = guidance.recipe(arm)
        record, rollout = runner.learn(
            learner, critic, co, collector, rng, cfg, u, checkpoint_diagnostics=True
        )
        guidance.check_metrics(record, arm, ppo.schedule(u, cfg), cfg)
        assert runner.step_count(learner.optimizer) == u - 19
        if u == 19:
            saved = collector.checkpoint()
            collector.restore(saved)
            assert torch.equal(rollout.code[0, :, -1], observed)
        assert not hasattr(policy, "step2")
        assert frozen_fingerprint(policy) == frozen
        assert all(p.grad is None for p in teacher.parameters())
        assert rollout.code.shape == (2, 4, 298)


def test_evaluation_cannot_substitute_one_arm_or_a_warmup():
    from scripts.v3.step2_eval import BASE, ORIGINAL, check_arm, expected

    check_arm(None, "vo2", "new")
    for arm in ("original", "a3", *guidance.ARMS):
        identity = dict(
            config=expected(arm),
            seed=1,
            collection_seed=1240100000,
            original=BASE,
            variant="VO2",
            revision="new",
            kl_reference={"mode": "vo2"},
        )
        card = dict(
            identity=identity, step=306, checkpoint=ORIGINAL if arm == "original" else "abc"
        )
        check_arm(card, arm, "new")
        for key in ("a3", "original", *guidance.ARMS):
            if key != arm:
                with pytest.raises(ValueError):
                    check_arm(card, key, "new")
        with pytest.raises(ValueError):
            check_arm(dict(card, step=20), arm, "new")
        with pytest.raises(ValueError):
            check_arm(card, "vo2", "new")
        with pytest.raises(ValueError):
            check_arm(dict(card, identity=dict(identity, original="changed")), arm, "new")
