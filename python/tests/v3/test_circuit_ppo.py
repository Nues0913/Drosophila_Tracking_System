"""V3 PPO keeps simulator state, teacher and critic outside the actor."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import pytest
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.train.config import scenario_rows
from flytrack_v2.train.ppo import CRITIC_FEATURES, Critic, schedule
from flytrack_v3.circuit import PLASTIC
from flytrack_v3.plasticity import Fit
from flytrack_v3.ppo_likelihood import applied_spec
from flytrack_v3.ppo_reward import approach_cost, approach_spec, collect_with_cost
from test_circuit_gate import sample_proof
from torch import nn

from scripts.v3.circuit_export import completed
from scripts.v3.circuit_factor_eval import matched_pair
from scripts.v3.circuit_ppo import (
    ALGORITHM,
    CONFIG,
    RECIPE,
    SPEED_GROUP,
    SPEED_STUDY,
    anchor_identity,
    check_history,
    check_kl,
    configure_reward,
    parameters,
    restrict,
    run,
    separate,
    speed_identity,
    structural_recipe,
)


def test_cost_is_one_sided_bounded_and_has_no_actor_gradient():
    d = torch.tensor([[1.2, 1.0, 0.665, 0.33, 0.2, 0.9, 1.1]], requires_grad=True)
    cost = approach_cost(d[:, :-1], d[:, 1:])
    torch.testing.assert_close(cost, torch.tensor([[0.0, 2.5, 7.5, 0.0, 0.0, 0.0]]))
    assert not cost.requires_grad
    for bad in (d[:-1], d.T, d * float("nan"), d * float("inf"), -d):
        with pytest.raises(ValueError):
            approach_cost(d, bad)


def test_cost_preserves_reset_boundaries_and_only_replaces_rewards():
    @dataclass
    class Sample:
        code: torch.Tensor
        reward: torch.Tensor
        features: torch.Tensor
        terminated: torch.Tensor
        truncated: torch.Tensor

    class World:
        walls = (0, 0, 10, 10)
        agent_radius, target_radius, following = 0.18, 0.15, 1.0

        def __init__(self):
            self.buffer = torch.zeros(1)

        def step(self, end):
            return SimpleNamespace(info={"distance_m": self.buffer.fill_(end)})

    # The first three worlds implement a collision, time limit, and forced
    # cut. Their first next-episode observations all differ from the endpoints.
    class Collector:
        worlds = [World() for _ in range(4)]
        walls = World.walls

        def collect_ppo(self, steps, *, kickstart):
            assert steps == 2 and kickstart
            for end in ([0.33, 1.0, 0.665, 0.665], [1.0, 1.0, 1.0, 0.33]):
                for w, value in zip(self.worlds, end, strict=True):
                    w.step(value)
            return self.batch, dict(reward_per_step=self.batch.reward.mean())

    collector = Collector()
    original = collector.worlds
    features = torch.zeros(2, 4, 24)
    features[..., 2] = torch.tensor([[1, 1, 1, 1], [1.2, 0.4, 1.5, 0.665]]) / 5
    base = collector.batch = Sample(
        torch.ones(2, 4, 298),
        torch.tensor([[-10.0, 1, 1, 1], [1, 1, 1, -10]]),
        features,
        torch.tensor([[True, True, False, False], [False, False, False, True]]),
        torch.tensor([[False, False, True, False], [False] * 4]),
    )
    shaped, metrics = collect_with_cost(collector, 2, kickstart=True)
    assert collector.worlds is original and shaped is not base
    assert shaped.code is base.code and shaped.features is features
    assert shaped.terminated is base.terminated and shaped.truncated is base.truncated
    torch.testing.assert_close(
        base.reward - shaped.reward, torch.tensor([[10.0, 0, 2.5, 2.5], [0, 0, 0, 7.5]])
    )
    assert metrics["approach_share"] == 0.5 and metrics["approach_cost_peak"] == 10
    assert metrics["reward_per_step"] == base.reward.mean()
    base.terminated[0, 0] = False
    with pytest.raises(ValueError, match="misaligned"):
        collect_with_cost(collector, 2, kickstart=True)
    assert collector.worlds is original
    with pytest.raises(AssertionError):
        collect_with_cost(collector, 2, kickstart=False)
    assert collector.worlds is original


def test_occlusion_guidance_changes_one_loss_coefficient_only():
    baseline = parameters(256, 306)
    snapshot = deepcopy(baseline)
    args = dict(
        parent="VO2",
        seed=1,
        anchor="vo2",
        every=48,
        offset=0,
        chemical_factor=1,
        tau_factor=1,
        max_delta=0.25,
        approach_cost=False,
        speed_control=None,
        stronger_speed_guidance=True,
    )
    assert baseline["occlusion_speed"]["coef"] == 0.02
    guided = configure_reward(baseline, SimpleNamespace(**args))
    assert baseline == snapshot
    snapshot["occlusion_speed"]["coef"] = 0.10
    assert guided == snapshot
    assert not guided["occlusion_speed"]["trains_readout"]
    for key, value in (
        ("small_exploration", True),
        ("applied_ratio", True),
        ("speed_control", ("a", "b")),
        ("parent", "RW2"),
        ("seed", 2),
        ("approach_cost", True),
        ("chemical_factor", 3),
        ("max_delta", 0.75),
        ("tau_factor", 3),
        ("anchor", "stage1"),
        ("every", 96),
    ):
        with pytest.raises(ValueError):
            configure_reward(baseline, SimpleNamespace(**{**args, key: value}))


def test_applied_ratios_are_disjoint_from_cost_and_speed_trials():
    args = SimpleNamespace(
        parent="VO2",
        seed=1,
        applied_ratio=True,
        approach_cost=False,
        speed_control=None,
        anchor="vo2",
        offset=0,
        every=48,
        chemical_factor=1,
        tau_factor=1,
        max_delta=0.25,
    )
    cfg = parameters(256, 306)
    matched = configure_reward(cfg, args)
    assert matched == dict(cfg, applied_ratio=applied_spec())
    assert "applied_ratio" not in cfg
    for edit in (dict(approach_cost=True), dict(speed_control=("a", "b")), dict(every=24)):
        with pytest.raises(ValueError):
            configure_reward(cfg, SimpleNamespace(**{**vars(args), **edit}))
    plan = schedule(0, cfg)
    entry = dict(
        update=1,
        actor_lr=plan.actor_lr,
        critic_lr=plan.critic_lr,
        kick_lambda=plan.kick_lambda,
        env_steps=32768,
        epochs_run=4,
        speed_limited_share=0.5,
        turn_limited_share=0.75,
        either_limited_share=0.9,
        both_limited_share=0.35,
        disabled_share=0.05,
    )
    assert check_history([entry], matched, 1) == (0, 32)
    for bad in (
        cfg,
        dict(matched, approach_cost=approach_spec()),
        dict(matched, applied_ratio=dict(applied_spec(), speed_max=0.6)),
    ):
        with pytest.raises(ValueError):
            check_history([entry], bad, 1)
    with pytest.raises(ValueError):
        check_history([dict(entry, both_limited_share=0)], matched, 1)


def test_cost_requires_a_separate_critic_history_and_frozen_readout():
    base = parameters(256, 306)
    args = SimpleNamespace(
        parent="VO2",
        seed=2,
        approach_cost=True,
        speed_control=None,
        anchor="vo2",
        offset=0,
        every=48,
        chemical_factor=1,
        tau_factor=1,
        max_delta=0.25,
    )
    cfg = configure_reward(base, args)
    assert cfg == dict(base, approach_cost=approach_spec()) and "approach_cost" not in base
    for edit in (
        dict(seed=0),
        dict(seed=6),
        dict(parent="RW2"),
        dict(speed_control=["p", "q"]),
        dict(offset=1),
    ):
        with pytest.raises(ValueError):
            configure_reward(base, SimpleNamespace(**{**vars(args), **edit}))
    plan = schedule(0, cfg)
    row = dict(
        update=1,
        actor_lr=plan.actor_lr,
        critic_lr=plan.critic_lr,
        kick_lambda=plan.kick_lambda,
        env_steps=32768,
        epochs_run=4,
        reward_per_step=1.1,
    )
    shaped = dict(
        row,
        approach_cost_mean=0.1,
        approach_cost_peak=0.3,
        approach_share=0.4,
        optimized_reward_per_step=1.0,
    )
    assert check_history([shaped], cfg, 1) == (0, 32)
    for wrong, spec in ((row, cfg), (shaped, base), (dict(shaped, approach_cost_mean=0.2), cfg)):
        with pytest.raises(ValueError):
            check_history([wrong], spec, 1)


def test_vo2_kl_anchor_is_not_the_actor_or_the_rollback_baseline():
    parent = "unmodified"
    start = "qualified_student"
    assert anchor_identity("vo2", "VO2", parent, start) == dict(mode="vo2", dynamics=parent)
    assert anchor_identity("stage1", "VO2", parent, start)["dynamics"] == start
    for variant, initial in (("RW2", start), ("ER2", start), ("VO2", parent)):
        with pytest.raises(ValueError):
            anchor_identity("vo2", variant, parent, initial)
    with pytest.raises(ValueError):
        anchor_identity("unregistered", "VO2", parent, start)


@pytest.mark.parametrize("variant", ["RW2", "ER2"])
def test_structural_controls_use_their_own_unmodified_graph(variant):
    assert anchor_identity("structural-parent", variant, "original", "student") == dict(
        mode="structural-parent", variant=variant, dynamics="original"
    )
    for graph, start in [(variant, "original"), ("VO2", "student"), ("V2", "student")]:
        with pytest.raises(ValueError):
            anchor_identity("structural-parent", graph, "original", start)
    with pytest.raises(ValueError):
        anchor_identity("stage1", variant, "original", "student")


@pytest.mark.parametrize("variant", ["RW2", "ER2"])
def test_structural_ppo_cannot_skip_matching_by_using_the_default_anchor(variant, monkeypatch):
    def reject_load(*args, **kwargs):
        pytest.fail("unmatched structural run reached model loading")

    monkeypatch.setattr("scripts.v3.circuit_ppo.load_circuit", reject_load)
    for anchor, main in (
        ("stage1", None),
        ("stage1", "vo2"),
        ("vo2", None),
        ("structural-parent", None),
    ):
        args = SimpleNamespace(
            parent=variant,
            anchor=anchor,
            match_main=main,
            seed=1,
            device="cpu",
            models=None,
            envs=256,
            updates=306,
            epochs=4,
            minibatches=8,
            lr=3e-4,
            offset=0,
            every=48,
            until=None,
            speed_control=None,
            approach_cost=False,
        )
        with pytest.raises(ValueError, match="structural"):
            run(args)


def test_paper_warmup_and_development_budget():
    cfg = parameters(40, 48)
    assert cfg["total_env_steps"] == 245760
    assert cfg["activity_coef"] == 1e-4
    assert cfg["scenarios"] == dict(normal=0.4, occlusion=0.25, noise=0.2, conflict=0.15)
    assert cfg["occlusion_speed"]["coef"] == 0.02 and not cfg["occlusion_speed"]["trains_readout"]
    assert cfg["occlusion_turn"]["coef"] == 0.2
    assert CRITIC_FEATURES == 24
    assert not schedule(19, cfg).actor_on and schedule(19, cfg).actor_lr == 0
    assert schedule(20, cfg).actor_lr == pytest.approx(0.0003 / 20)
    assert schedule(39, cfg).actor_lr == 0.0003
    for values in [(20, 40), (21, 60), (20, 60, 0), (20, 60, 4, 7), (40, 60, 4, 8, 0.01)]:
        with pytest.raises(ValueError):
            parameters(*values)


def test_full_manuscript_budget_and_largest_remainder():
    cfg = parameters(256, 306)
    assert cfg["rows"] == 1024 and cfg["micro_batch"] == 128
    assert cfg["total_env_steps"] == 10027008
    assert cfg["total_env_steps"] - cfg["rows"] * cfg["rollout_steps"] < 10000000
    assert Counter(scenario_rows(cfg["scenarios"], 256)) == dict(
        normal=103, occlusion=64, noise=51, conflict=38
    )
    assert schedule(40, cfg).kick_lambda > 0
    assert schedule(305, cfg).kick_lambda == 0
    with pytest.raises(ValueError):
        parameters(256.0, 306)


@pytest.mark.parametrize("variant", ["RW2", "ER2"])
def test_matched_controls_cannot_change_the_main_reward_or_seed(variant):
    args = SimpleNamespace(
        seed=2,
        parent=variant,
        anchor="structural-parent",
        speed_control=None,
        offset=0,
        every=48,
        lr=0.0003,
        tau_factor=1,
        chemical_factor=1,
        max_delta=0.25,
        approach_cost=False,
    )
    cfg = parameters(256, 306)
    origin = 1_240_200_000
    identity = dict(
        algorithm=ALGORITHM,
        variant="VO2",
        study="circuit-development",
        seed=2,
        config=deepcopy(cfg),
        collection_seed=origin,
        kl_reference=dict(mode="vo2"),
        retention=dict(gate=dict(eligible=True)),
        original="stage1",
        recipe_sha256=[file_sha256(CONFIG), file_sha256(RECIPE)],
        circuit_limits=asdict(
            Fit(
                seed=origin,
                lr=0.0003,
                chemical_factor=1,
                tau_factor=1,
                max_delta=0.25,
                pair_weight=0,
            )
        ),
    )
    identity.update(sample_proof())
    card = dict(
        identity=identity,
        step=306,
        env_steps=10027008,
        actor_steps=9152,
        dynamics="stage2",
        audit=dict(neutral=dict(eligible=True)),
        privilege_check=dict(action_error=0.0, privileged_removed=True),
        replay=dict(restoration_error=0.0),
        stage1_replay=dict(restoration_error=0.0),
    )
    card["audit"].update(signed_graph_unchanged=True)
    card["audit"]["neutral"].update(frozen="x", dynamics="stage2", finite_64s=True)
    assert structural_recipe(cfg, args, card) == cfg
    for bad in ("lost-round", "altered-lr", "missing-proof"):
        tampered = deepcopy(card)
        r = tampered["identity"]["retention"]
        if bad == "missing-proof":
            del r["training"]
        elif bad == "lost-round":
            r["training"]["students"].pop()
        else:
            r["training"]["students"][1]["identity"]["fit"]["lr"] = 0.002
        with pytest.raises(ValueError):
            structural_recipe(cfg, args, tampered)
    args.applied_ratio = True
    with pytest.raises(ValueError):
        structural_recipe(cfg, args, card)
    args.applied_ratio = False
    identity["config"]["applied_ratio"] = applied_spec()
    assert structural_recipe(cfg, args, card) == dict(cfg, applied_ratio=applied_spec())
    identity["config"]["approach_cost"] = approach_spec()
    with pytest.raises(ValueError):
        structural_recipe(cfg, args, card)
    del identity["config"]["approach_cost"], identity["config"]["applied_ratio"]
    args.approach_cost = True
    with pytest.raises(ValueError):
        structural_recipe(cfg, args, card)
    args.approach_cost = False
    identity["config"]["approach_cost"] = approach_spec()
    assert structural_recipe(cfg, args, card) == dict(cfg, approach_cost=approach_spec())
    assert "approach_cost" not in cfg
    for change in (dict(seed=1), dict(actor_lr=0.0002), dict(algorithm=SPEED_STUDY)):
        other = deepcopy(card)
        if "actor_lr" in change:
            other["identity"]["config"].update(change)
        else:
            other["identity"].update(change)
        with pytest.raises(ValueError):
            structural_recipe(cfg, args, other)
    identity["config"]["approach_cost"]["scale"] = 5.0
    with pytest.raises(ValueError):
        structural_recipe(cfg, args, card)


def test_rejection_of_spurious_step_count_and_kl_streak():
    cfg = parameters(20, 44, 2, 2)
    history = []
    for u in range(24):
        plan = schedule(u, cfg)
        history.append(
            dict(
                update=u + 1,
                actor_lr=plan.actor_lr,
                critic_lr=plan.critic_lr,
                kick_lambda=plan.kick_lambda,
                env_steps=(u + 1) * 32 * 80,
                epochs_run=2,
                approx_kl=0.1 if u >= 22 else 0.0,
            )
        )
    assert check_history(history, cfg, 24) == (16, 96)
    check_kl(history, cfg)
    history[21]["approx_kl"] = 0.09
    with pytest.raises(ValueError, match="KL"):
        check_kl(history, cfg)
    history[21]["epochs_run"] = 0
    with pytest.raises(ValueError, match="inconsistent"):
        check_history(history, cfg, 24)


def test_separate_and_apply_biological_projection_on_every_minibatch():
    policy = nn.Module()
    policy.core = nn.Module()
    for k in PLASTIC:
        setattr(policy.core, k.split(".")[-1], nn.Parameter(torch.zeros(3)))
    policy.core.plastic_index = torch.tensor([1])
    policy.readout = nn.Linear(3, 2).requires_grad_(False)
    critic = Critic()
    teacher = deepcopy(policy).requires_grad_(False)
    optimizer = torch.optim.Adam(policy.core.parameters(), lr=0.01)
    separate(policy, teacher, critic, optimizer)
    calls = []
    restrict(
        SimpleNamespace(
            p=policy,
            optimizer=optimizer,
            cfg=SimpleNamespace(lr=0.01),
            project=lambda: calls.append(1),
        )
    )
    for _ in range(2):
        optimizer.zero_grad()
        sum(t.sum() for t in policy.core.parameters()).backward()
        optimizer.step()
    assert calls == [1, 1] and policy.core.gain_theta[1] == 0 and policy.core.gain_theta[0] != 0
    assert all(p.grad is None for p in teacher.parameters())
    with pytest.raises(ValueError):
        separate(policy, teacher, policy.core, optimizer)
    policy.readout.requires_grad_(True)
    with pytest.raises(ValueError):
        separate(policy, teacher, critic, optimizer)


def test_no_critic_only_partial_or_unverified_checkpoint_can_be_exported():
    card = dict(
        identity=dict(**sample_proof(), algorithm=ALGORITHM, config=parameters(256, 306)),
        step=306,
        env_steps=10027008,
        audit=dict(
            signed_graph_unchanged=True,
            neutral=dict(eligible=True, frozen="x", dynamics="stage2", finite_64s=True),
        ),
        actor_steps=48,
        dynamics="stage2",
        privilege_check=dict(action_error=0.0, privileged_removed=True),
        replay=dict(restoration_error=0.0),
        stage1_replay=dict(restoration_error=0.0),
    )
    with pytest.raises(ValueError):
        completed(dict(card, identity={"study": "circuit-development"}, step=96))
    completed(card)
    for edit in (
        dict(step=40),
        dict(actor_steps=0),
        dict(dynamics=card["identity"]["original"]),
        dict(step=48),
        dict(env_steps=0),
        dict(audit={}),
        dict(privilege_check={}),
        dict(stage1_replay=dict(restoration_error=1)),
    ):
        with pytest.raises(ValueError):
            completed({**card, **edit})


def test_speed_comparison_cannot_unfreeze_bias_turn_or_extra_readout():
    p = nn.Module()
    p.core = nn.Module()
    for key in PLASTIC:
        setattr(p.core, key.split(".")[-1], nn.Parameter(torch.zeros(3)))
    p.readout = nn.Module()
    p.readout.speed_weight = nn.Parameter(torch.ones(2))
    p.readout.speed_bias = nn.Parameter(torch.zeros(1), requires_grad=False)
    p.readout.turn = nn.Parameter(torch.zeros(5), requires_grad=False)
    critic = Critic()
    teacher = deepcopy(p).requires_grad_(False)
    opt = torch.optim.Adam(x for x in p.parameters() if x.requires_grad)
    separate(p, teacher, critic, opt, speed_study=True)
    with pytest.raises(ValueError):
        separate(p, teacher, critic, opt)
    for illegal in (p.readout.speed_bias, p.readout.turn):
        illegal.requires_grad_(True)
        with pytest.raises(ValueError):
            separate(p, teacher, critic, opt, speed_study=True)
        illegal.requires_grad_(False)
    p.readout.speed_weight = nn.Parameter(torch.zeros(3))
    with pytest.raises(ValueError):
        separate(p, teacher, critic, torch.optim.Adam(p.parameters()), speed_study=True)


def test_speed_study_requires_shared_warmup_and_complete_ppo_control():
    common = dict(
        study="circuit-development",
        algorithm=ALGORITHM,
        revision="original",
        variant="VO2",
        seed=1,
        config=parameters(256, 306),
        original="kept4",
        kl_reference=dict(mode="vo2", dynamics="parent"),
        data=["wind", "puff"],
        retention=dict(gate=dict(eligible=True)),
    )
    control = dict(
        identity=common,
        step=306,
        actor_steps=9152,
        env_steps=10027008,
        dynamics="trained",
        checkpoint="control",
        vectors="three",
        audit=dict(neutral=dict(eligible=True)),
        privilege_check=dict(action_error=0.0, privileged_removed=True),
        replay=dict(restoration_error=0.0),
        stage1_replay=dict(restoration_error=0.0),
    )
    fork = dict(
        control, step=20, actor_steps=0, env_steps=655360, dynamics="kept4", checkpoint="warmup"
    )
    args = dict(common, revision="speed")
    info = speed_identity(args, control, fork)
    assert info["extra"] == SPEED_GROUP and info["algorithm"] == SPEED_STUDY
    assert info["extra_lr"] == 3e-4 and info["radius"] == 0.05
    assert info["control_checkpoint"] == "control" and info["warmup_checkpoint"] == "warmup"
    joint = dict(control, identity=info, factor_replay=dict(restoration_error=0.0))
    matched_pair(joint, control)
    with pytest.raises(ValueError):
        completed(joint)
    for edit in (
        dict(step=19),
        dict(actor_steps=1),
        dict(dynamics="other"),
        dict(identity=dict(common, seed=2)),
        dict(privilege_check=dict(privileged_removed=False)),
    ):
        with pytest.raises(ValueError):
            speed_identity(args, control, dict(fork, **edit))
    for edit in (dict(step=288), dict(stage1_replay=dict(restoration_error=0.01))):
        with pytest.raises(ValueError):
            speed_identity(args, dict(control, **edit), fork)
    for edit in (dict(step=288), dict(env_steps=1), dict(factor_replay=dict(restoration_error=1))):
        with pytest.raises(ValueError):
            matched_pair(dict(joint, **edit), control)
    with pytest.raises(ValueError):
        matched_pair(joint, dict(control, checkpoint="wrong"))
    with pytest.raises(ValueError):
        matched_pair(dict(joint, identity=dict(info, extra="core.bias")), control)
