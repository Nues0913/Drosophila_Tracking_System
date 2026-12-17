"""Final single-seed pursuit arms are non-deployable, mutually exclusive training studies."""

from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.train.config import SCENARIO_NAMES, WORLD_NAMES
from flytrack_v3 import ppo_recovery as r
from flytrack_v3.ppo_wave2 import configure as prior

from scripts.v3 import circuit_ppo as runner
from scripts.v3.circuit_export import completed


def options(arm):
    return dict(
        parent="VO2",
        seed=1,
        anchor="vo2",
        every=96,
        offset=0,
        chemical_factor=1,
        tau_factor=1,
        max_delta=0.25,
        approach_cost=False,
        speed_control=None,
        recovery=arm,
    )


@pytest.mark.parametrize("arm", r.ARMS)
def test_treatment_is_locked_to_the_same_baseline(arm):
    base = runner.parameters(256, 306)
    expected = prior(base, "conflict")
    cfg = runner.configure_reward(base, SimpleNamespace(**options(arm)))
    spec = cfg["wave2"]
    assert spec["arm"] == arm and spec["registration"] == "eef735d"
    assert spec["base"] == expected["wave2"]
    assert dict(cfg, wave2=spec["base"]) == expected
    assert cfg["total_env_steps"] == 10_027_008
    assert "approach_cost" not in cfg and not cfg["occlusion_speed"]["trains_readout"]
    for override in [
        dict(seed=2),
        dict(parent="RW2"),
        dict(anchor="stage1"),
        dict(approach_cost=True),
        dict(bias3="split"),
        dict(wave1="heading"),
        dict(wave2="conflict"),
        dict(small_exploration=True),
        dict(every=48),
        dict(offset=1),
        dict(max_delta=0.3),
    ]:
        with pytest.raises(ValueError):
            runner.configure_reward(base, SimpleNamespace(**dict(options(arm), **override)))
    with pytest.raises(ValueError):
        completed(dict(identity=dict(algorithm=r.ALGORITHM), audit={}))
    with pytest.raises(ValueError, match="noncanonical"):
        runner.check_history([{}], dict(cfg, wave2=dict(spec, registration="fake")), 1)


def batch(start=160):
    code = torch.zeros(32, 2, 298)
    code[:, :, -4:] = 1
    features = torch.zeros(32, 2, 24)
    features[..., 16] = 1
    features[..., 23] = torch.arange(start, start + 32)[:, None] / 1200
    b = SimpleNamespace(
        code=code,
        features=features,
        speed_group=torch.ones(32, 2, dtype=torch.uint8),
        turn_label=torch.ones(32, 2),
        terminated=torch.zeros(32, 2, dtype=torch.bool),
        truncated=torch.zeros(32, 2, dtype=torch.bool),
    )
    tags = torch.tensor(
        [[WORLD_NAMES.index(k), 0, SCENARIO_NAMES.index("occlusion")] for k in ("wind", "v1compat")]
    )
    return b, tags


def test_integrated_loss_measures_net_turn_not_independent_steps():
    x, tags = batch()
    weights = r.impulse_windows(x, tags)
    assert weights[:, 0].tolist() == [4.0] * 25 and not weights[:, 1].any()
    v = torch.tensor([[0.6, -1.0], [1.4, 1.0]] * 16)
    assert (v[:, 0] - 1).abs().mean() > 0.3
    assert r.angular_cost(v, x.turn_label, weights) < 1e-12
    v = torch.zeros_like(v, requires_grad=True)
    cost = r.angular_cost(v, x.turn_label, weights)
    torch.testing.assert_close(cost, torch.tensor(1.5))
    cost.backward()
    assert (v.grad[:, 0] < 0).all() and not v.grad[:, 1].any()


@pytest.mark.parametrize("why", ["lost", "wall", "drop_odor", "drop_wind", "cut", "end"])
def test_windows_do_not_bridge_missing_or_ineligible_steps(why):
    x, tags = batch(224)
    if why == "lost":
        x.speed_group[10, 0] = 3
    if why == "wall":
        x.speed_group[10, 0] = 0
    if why == "drop_odor":
        x.code[10, 0, 296] = 0
    if why == "drop_wind":
        x.code[10, 0, 297] = 0
    if why == "cut":
        x.truncated[10, 0] = True
    if why == "end":
        x.terminated[10, 0] = True
    w = r.impulse_windows(x, tags)
    assert w[:, 0].tolist() == [4.0] * 3 + [0.0] * 8 + [1.0] * 14
    assert not w[:, 1].any()


def test_no_teacher_window_means_zero_gradient_and_no_credit():
    x, tags = batch()
    x.speed_group[:] = 3
    ext = r.Auxiliary("impulse", x, tags, None)
    mode = torch.randn(32, 2, 2, requires_grad=True)
    loss = ext.loss(mode, x.turn_label, torch.arange(2))
    loss.backward()
    assert not torch.count_nonzero(mode.grad) and not loss
    row = {k: float(v) for k, v in ext.metrics().items()}
    r.check_metrics(row, "impulse", True, {"rows": 2})
    row["recovery_loss"] = 0.2
    with pytest.raises(ValueError):
        r.check_metrics(row, "impulse", True, {"rows": 2})


def test_labels_and_range_are_not_synthesized_from_hidden_target():
    x, tags = batch(232)
    w = r.impulse_windows(x, tags)
    assert int((w == 4).sum()) == 1
    x.features[:, :, :16] = torch.randn_like(x.features[:, :, :16]) * 100
    x.features[:, :, 17:23] = -9
    assert torch.equal(w, r.impulse_windows(x, tags))
    ext = r.Auxiliary("impulse", x, tags, None)
    mode = torch.zeros(32, 2, 2, requires_grad=True)
    loss = ext.loss(mode, x.turn_label, torch.arange(2))
    loss.backward()
    assert not mode.grad[..., 0].any() and not mode.grad[:, 1].any()
    assert torch.all(mode.grad[:, 0, 1] < 0)
    x.features[7, :, 23] = 185 / 1200
    with pytest.raises(ValueError, match="boundary"):
        r.impulse_windows(x, tags)


def test_diagnostic_scope_and_counts():
    row = dict(
        recovery_loss=0.04,
        epochs_run=4.0,
        **dict(zip(r.PATH_COUNTS, (320, 300, 64, 12, 20), strict=True)),
    )
    r.check_metrics(row, "pathwise", True, {"rows": 3})
    for changed in [
        dict(recovery_loss=3.0),
        dict(recovery_loss=float("nan")),
        dict(recovery_active=299),
        dict(recovery_first_contact=0),
        dict(recovery_eligible=0),
        dict(recovery_early=3),
    ]:
        with pytest.raises(ValueError):
            r.check_metrics(dict(row, **changed), "pathwise", True, {"rows": 3})
    for arm, on in [("pathwise", False), ("barrier", True), ("impulse", True), (None, False)]:
        with pytest.raises(ValueError):
            r.check_metrics(row, arm, on, {"rows": 3})


def test_pursuit_cannot_be_used_by_other_studies():
    with pytest.raises(ValueError):
        r.configure(runner.parameters(256, 306), "combine")
    with pytest.raises(ValueError):
        r.configure(runner.parameters(48, 40), "pathwise")
    with pytest.raises(ValueError):
        r.Auxiliary("barrier", None, None, None)
