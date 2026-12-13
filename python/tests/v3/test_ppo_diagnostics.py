"""PPO audits use stratified rows and a separate final-parameter KL estimate."""

import itertools
import math
from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.interfaces import ActionDistribution, PolicyStep
from flytrack_v2.train.config import MOTION_NAMES, SCENARIO_NAMES, WORLD_NAMES
from flytrack_v2.train.ppo import Rollout, schedule
from flytrack_v3 import ppo_diagnostics
from flytrack_v3.ppo_likelihood import applied_ratio, applied_spec

from scripts.v3 import circuit_ppo


def batch(rows=5):
    shape = 3, rows
    latent = torch.linspace(-1.1, 1.5, 6 * rows).reshape(*shape, 2)
    dist = ActionDistribution(torch.zeros_like(latent), torch.zeros(2), 0.5, 1.5)
    return Rollout(
        code=torch.zeros(*shape, 298),
        latent=latent,
        logp=dist.log_prob(latent),
        features=torch.zeros(*shape, 24),
        reward=torch.ones(shape),
        terminated=torch.ones(shape, dtype=torch.bool),
        truncated=torch.zeros(shape, dtype=torch.bool),
        final_features=torch.zeros(*shape, 24),
        last_features=torch.zeros(rows, 24),
        central=torch.zeros(rows, 1),
        initial=torch.zeros(1, 1),
    )


class FixedMean:
    """Exercise the frozen recurrent replay and its sparse-call check."""

    core = SimpleNamespace(substeps=1)

    def __init__(self):
        self.mean = torch.zeros(2)
        self.matrix = torch.eye(1).to_sparse_csr()
        self.widths = []

    def forward_code(self, code, state):
        assert not torch.is_grad_enabled()
        self.widths.append(len(code))
        dist = ActionDistribution(self.mean.expand(len(code), 2), torch.zeros(2), 0.5, 1.5)
        return PolicyStep(dist, torch.sparse.mm(self.matrix, state.T).T, {})


@pytest.mark.parametrize("occluded", [False, True])
def test_privilege_replay_samples_each_stratum_and_reports_actual_steps(monkeypatch, occluded):
    tags = torch.cartesian_prod(torch.arange(2), torch.arange(2), torch.arange(4)).repeat(2, 1)
    rollout = batch(len(tags))
    # Only the second row of each occlusion stratum has any hidden steps.
    if occluded:
        rollout.features[1:, 17::4, 16] = 1.0
    calls = []
    replay = circuit_ppo._actor_replay

    def record(policy, data, rows, **kwargs):
        calls.append((rows.tolist(), data.features is None, data.reward is None))
        return replay(policy, data, rows, **kwargs)

    monkeypatch.setattr(circuit_ppo, "_actor_replay", record)
    result = circuit_ppo.check_replay(FixedMean(), rollout, tags.byte())
    assert result["rows"] == 16 and result["steps"] == 3
    assert result["privileged_removed"] and result["action_error"] == 0
    assert result["occlusion_scenario_rows"] == 4
    assert result["occluded_steps"] == result["available_occluded_steps"] == 8 * occluded
    strata = result["strata"]
    assert [(s["world"], s["motion"], s["scenario"]) for s in strata] == list(
        itertools.product(WORLD_NAMES, MOTION_NAMES, SCENARIO_NAMES)
    )
    rows = [s["row"] for s in strata]
    assert calls == [(rows, False, False), (rows, True, True)]
    assert rows[1::4] == ([17, 21, 25, 29] if occluded else [1, 5, 9, 13])


def test_strata_reject_missing_instances_or_misaligned_occlusion_flags():
    tags = torch.cartesian_prod(torch.arange(2), torch.arange(2), torch.arange(4))
    with pytest.raises(ValueError, match="four instances"):
        ppo_diagnostics.replay_subset(tags[:12], batch(12))
    with pytest.raises(ValueError, match="occlusion scenario"):
        ppo_diagnostics.replay_subset(tags[::4], batch(4))
    rollout = batch(16)
    with pytest.raises(ValueError, match="misaligned"):
        ppo_diagnostics.replay_subset(tags[:-1], rollout)
    rollout.features[0, 0, 16] = 1
    with pytest.raises(ValueError, match="stratum"):
        ppo_diagnostics.replay_subset(tags, rollout)


def test_checkpoint_kl_uses_expm1_and_every_step_of_a_ragged_batch(monkeypatch):
    rollout = batch()
    rollout.logp.zero_()
    change = torch.zeros_like(rollout.logp)
    change[0, 0], change[2, 4] = 1e-8, -2e-8

    def scores(policy, data, rows, **kwargs):
        return change[:, rows], None, None, None, None

    monkeypatch.setattr(ppo_diagnostics, "_actor_replay", scores)
    value = ppo_diagnostics.checkpoint_kl(None, rollout, 2)
    expected = sum(math.expm1(x) - x for x in change.flatten().tolist()) / change.numel()
    assert float(value) == pytest.approx(expected, abs=1e-24)
    assert value > 0 and value.dtype == torch.float64
    change[-1, -1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        ppo_diagnostics.checkpoint_kl(None, rollout, 2)


def physical_ratio(rollout):
    c = SensorContractV2()
    mean = torch.zeros_like(rollout.latent)
    std = torch.zeros(2)
    active = torch.ones_like(rollout.logp, dtype=torch.bool)
    active[:, -1] = False
    # Each step starts from rest, including one forced stop in every row batch.
    raw = ActionDistribution(mean, std, c.v_max, c.omega_max).squash(rollout.latent)
    limit = torch.tensor([0.05, 0.15])
    actual = torch.where(active[..., None], raw.clamp(-limit, limit), 0.0)
    return applied_ratio(rollout, list(zip(mean, actual, active, strict=True)), std, c)[0]


@pytest.mark.parametrize("applied", [False, True])
def test_learn_preserves_minibatch_kl_and_rescores_only_checkpoint_updates(monkeypatch, applied):
    cfg = circuit_ppo.parameters(20, 48, epochs=1, minibatches=1)
    cfg.update(rollout_steps=3, rows=5, micro_batch=2)
    rollout = batch()
    policy = FixedMean()
    optimizer = SimpleNamespace(param_groups=[])
    learner = SimpleNamespace(p=policy, optimizer=optimizer)
    collector = SimpleNamespace(collect_ppo=lambda *a, **kw: (rollout, {}))
    ratio = physical_ratio(rollout) if applied else None
    if applied:
        cfg["applied_ratio"] = applied_spec()
        monkeypatch.setattr(circuit_ppo, "collect_applied", lambda *a, **kw: (rollout, {}, ratio))

    def update(*args, actor_on, **kwargs):
        if actor_on:
            assert kwargs.get("action_log_ratio") is ratio
            policy.mean.copy_(torch.tensor([0.4, -0.3]))
            return dict(approx_kl=0.0)
        return {}

    monkeypatch.setattr(circuit_ppo, "ppo_update", update)
    monkeypatch.setattr(circuit_ppo, "update_applied", update)
    args = learner, None, optimizer, collector, None, cfg
    row, _ = circuit_ppo.learn(*args, 18)
    assert "checkpoint_approx_kl" not in row and not policy.widths
    warmup, _ = circuit_ppo.learn(*args, 19, checkpoint_diagnostics=True)
    assert warmup["checkpoint_approx_kl"] == 0
    assert policy.widths == [2] * 6 + [1] * 3
    policy.widths.clear()
    updated, _ = circuit_ppo.learn(*args, 20, checkpoint_diagnostics=True)
    assert updated["approx_kl"] == 0 and updated["checkpoint_kl_samples"] == 15
    assert policy.widths == [2] * 6 + [1] * 3
    means = policy.mean.expand_as(rollout.latent)
    if applied:
        x = ratio(means, torch.arange(5))
    else:
        dist = ActionDistribution(means, torch.zeros(2), 0.5, 1.5)
        x = dist.log_prob(rollout.latent) - rollout.logp
    expected = (x.double().expm1() - x.double()).mean()
    assert updated["checkpoint_approx_kl"] == pytest.approx(float(expected), rel=1e-10)
    assert updated["checkpoint_approx_kl"] > 0


def test_earlier_checkpoint_does_not_change_history_counters_or_early_stopping():
    cfg = circuit_ppo.parameters(20, 48, epochs=1, minibatches=1)
    history = []
    for u in range(cfg["kl_stop"]["patience"]):
        plan = schedule(u, cfg)
        history.append(
            dict(
                update=u + 1,
                env_steps=(u + 1) * cfg["rows"] * cfg["rollout_steps"],
                epochs_run=1,
                actor_lr=plan.actor_lr,
                critic_lr=plan.critic_lr,
                kick_lambda=plan.kick_lambda,
            )
        )
    history[0].update(checkpoint_approx_kl=100.0, checkpoint_kl_samples=80 * 32)
    assert circuit_ppo.check_history(history, cfg, len(history)) == (0, len(history))
    circuit_ppo.check_kl([history[0]] * len(history), cfg)
    with pytest.raises(ValueError, match="consecutive"):
        circuit_ppo.check_kl([dict(approx_kl=100, checkpoint_approx_kl=0)] * len(history), cfg)
    history[0]["checkpoint_kl_samples"] -= 1
    with pytest.raises(ValueError, match="checkpoint KL"):
        circuit_ppo.check_history(history, cfg, len(history))
