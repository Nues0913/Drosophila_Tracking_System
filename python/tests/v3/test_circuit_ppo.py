"""V3 PPO keeps simulator state, teacher and critic outside the actor."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.train.config import scenario_rows
from flytrack_v2.train.ppo import CRITIC_FEATURES, Critic, schedule
from flytrack_v3.circuit import PLASTIC
from torch import nn

from scripts.v3.circuit_export import completed
from scripts.v3.circuit_ppo import (
    ALGORITHM,
    anchor_identity,
    check_history,
    check_kl,
    parameters,
    restrict,
    separate,
)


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
        identity=dict(algorithm=ALGORITHM, config=dict(updates=48), original="stage1"),
        step=48,
        audit=dict(neutral=dict(eligible=True)),
        actor_steps=48,
        dynamics="stage2",
        privilege_check=dict(action_error=0.0, privileged_removed=True),
        replay=dict(restoration_error=0.0),
        stage1_replay=dict(restoration_error=0.0),
    )
    completed(card)
    for edit in (
        dict(step=40),
        dict(actor_steps=0),
        dict(dynamics="stage1"),
        dict(audit={}),
        dict(privilege_check={}),
        dict(stage1_replay=dict(restoration_error=1)),
    ):
        with pytest.raises(ValueError):
            completed({**card, **edit})
