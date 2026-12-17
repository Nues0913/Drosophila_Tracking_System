"""Training-only pathwise reward checks against the frozen critic and actuator contracts."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.train.ppo import critic_features
from flytrack_v2.world.v1compat import V1CompatWorld
from flytrack_v3 import ppo_pathwise as p

WALLS = (-5.0, -5.0, 5.0, 5.0)


def _fixture(targets, *, agent=(0, 0, 0), previous=(0.2, 0), walls=WALLS, dtype=torch.float64):
    """Use the real 24-column encoder, including the last transition after t=31."""
    target = torch.tensor(targets, dtype=torch.float32)
    n = target.size(-2)
    target = target.expand(33, n, 2).reshape(-1, 2)
    count = target.shape[0]
    flat = torch.zeros(count)
    inputs = dict(
        agent_pose=flat.new_tensor(agent).expand(count, 3),
        agent_velocity=flat.new_tensor(previous).expand(count, 2),
        target_pose=target,
        target_velocity=torch.zeros_like(target),
        occluded=torch.ones_like(flat),
        target_visible=flat,
        wind_velocity=torch.zeros_like(target),
        decoy_position=torch.zeros_like(target),
        decoy_active=flat,
        time_s=torch.arange(33).repeat_interleave(n) * 0.05 + 8,
    )
    features = critic_features(inputs, walls, 60, 0.5).reshape(33, n, -1).to(dtype)
    code = torch.zeros(32, n, 298, dtype=dtype)
    code[..., -4:] = 1
    end = torch.zeros(32, n, dtype=torch.bool)
    tags = torch.ones(n, 3, dtype=torch.uint8)
    r = SimpleNamespace(
        code=code,
        features=features[:-1],
        last_features=features[-1],
        terminated=end,
        truncated=end.clone(),
        speed_group=torch.ones_like(end, dtype=torch.uint8),
    )
    return r, tags


def _modes(n, v=0.2, omega=0, dtype=torch.float64):
    return torch.tensor([v, omega], dtype=dtype).expand(32, n, 2).clone().requires_grad_()


def test_recipe_has_physical_units_but_no_outer_coefficient():
    spec = p.recipe()
    assert json.loads(json.dumps(spec)) == spec
    contract = SensorContractV2()
    assert spec["dt_s"] == contract.control_dt == 0.05
    assert spec["linear_accel_m_s2"] == contract.linear_accel_max == 1.0
    assert spec["angular_accel_rad_s2"] == contract.angular_accel_max == 3.0
    assert spec["window"] * 2 == spec["steps"] == 32
    assert spec["weights"] == dict(near=2, far=1, heading=1, wall=2)
    assert not {"lambda", "coef", "coefficient"} & spec.keys()


def test_world_coordinates_from_rotated_critic_and_last_endpoint():
    walls = (-2.0, -7.0, 6.0, 5.0)
    targets = [[[1 + t * 0.01, -2]] for t in range(33)]
    r, tags = _fixture(targets, walls=walls, agent=(1, -4, math.pi / 2), previous=(0.23, -0.4))
    r.speed_group[:-1] = 0
    data = p.prepare(r, tags, walls)
    row = data.trace[0, 1, -1]
    assert row.tolist() == pytest.approx(
        [1, -4, math.pi / 2, 0.23, -0.4, 1.31, -2, 1.32, -2], abs=2e-6
    )
    assert not any(x.requires_grad for x in vars(data).values())
    r.last_features.zero_()
    assert row[-2:].tolist() == pytest.approx([1.32, -2], abs=2e-6)


def test_slew_and_midwindow_restart_match_frozen_world_exactly():
    commands = torch.tensor([[[0.49, 1.3]] * 8 + [[0.02, -1.1]] * 8], dtype=torch.float32)
    previous = torch.tensor([[[0.18, 0.05]] * 16])
    starts = torch.zeros(1, 16, dtype=torch.bool)
    starts[:, [0, 9]] = True
    r, tags = _fixture([[1, 0]], dtype=torch.float32)
    data = p.prepare(r, tags, WALLS)
    actual = p._apply(commands, previous, starts, data.limits)
    world = SimpleNamespace(
        _action_low=torch.tensor([0.0, -1.5]),
        _action_high=torch.tensor([0.5, 1.5]),
        _action_delta=torch.tensor([1.0, 3.0], dtype=torch.double) * 0.05,
    )
    for t in range(16):
        old = previous[:, t] if starts[0, t] else actual[:, t - 1]
        expected = V1CompatWorld._clip(world, commands[:, t], old)
        assert torch.equal(actual[:, t], expected)
    assert actual[0, 0].tolist() == pytest.approx([0.23, 0.20])
    assert actual[0, 9].tolist() == pytest.approx([0.13, -0.10], abs=2e-8)


@pytest.mark.parametrize("omega", [-1.5, 0.0, 1e-10, 1.5])
def test_integrated_arc_and_straight_line_derivative(omega):
    start = torch.zeros(1, 16, 3, dtype=torch.double)
    tri = torch.ones(1, 16, 16, dtype=torch.double).tril()
    rate = torch.tensor(omega, dtype=torch.double, requires_grad=True)
    applied = torch.stack((torch.full_like(rate, 0.38), rate)).expand(1, 16, 2)
    pos, yaw, _ = p._motion(start, applied, tri)
    duration = 0.8
    if abs(omega) > 1e-8:
        xy = [
            0.38 * math.sin(duration * omega) / omega,
            0.38 * (1 - math.cos(duration * omega)) / omega,
        ]
    else:
        xy = [0.38 * duration, 0.19 * duration**2 * omega]
    assert pos[0, -1].tolist() == pytest.approx(xy, abs=1e-12)
    assert yaw[0, -1].item() == pytest.approx(duration * omega)
    dy = torch.autograd.grad(pos[0, -1, 1], rate)[0].item()
    assert math.isfinite(dy)
    if abs(omega) < 1e-8:
        assert dy == pytest.approx(0.19 * duration**2, abs=1e-10)


@pytest.mark.parametrize("gap", ["wall_rule", "visible", "stale", "terminated", "truncated"])
def test_breaks_never_carry_contact_motion_or_gradient_across_segment(gap):
    r, tags = _fixture([[0.346, 0]])
    if gap == "wall_rule":
        r.speed_group[7] = 0
    elif gap == "visible":
        r.features[7, :, 16] = 0
        r.speed_group[7] = 4
    elif gap == "stale":
        r.code[7, :, -4:] = 0
    else:
        getattr(r, gap)[7] = True
        # A new episode's target, location and clock are not a valid endpoint for t=7.
        r.features[8:, :, 23] -= 0.004
        r.last_features[:, 23] -= 0.004
        r.features[8:, :, 9] += 0.20
        r.last_features[:, 9] += 0.20
    d = p.prepare(r, tags, WALLS)
    modes = _modes(1)
    value, counts = p.loss(modes, d, torch.tensor([0]))
    # .346 -> .336 -> .326 (first contact) at each actual restart.
    assert counts.tolist() == [31, 6, 3, 3, 25]
    value.backward()
    assert torch.nonzero(modes.grad[:, 0, 0]).flatten().tolist() == [0, 1, 8, 9, 16, 17]
    assert (modes.grad[:, 0, 0] >= 0).all()
    altered = modes.detach().clone()
    altered[2:8] = torch.tensor([0.49, 1.3])
    other, other_counts = p.loss(altered, d, torch.tensor([0]))
    assert torch.equal(other, value)
    assert torch.equal(other_counts, counts)


def test_first_contact_preserves_cost_and_keeps_opportunity_denominator():
    r, tags = _fixture([[0.346, 0]])
    d = p.prepare(r, tags, WALLS)
    modes = _modes(1)
    cost, counts = p.loss(modes, d, torch.tensor([0]))
    assert counts.tolist() == [32, 4, 2, 2, 28]

    def near(x):
        z = (0.67 - x) / 0.34
        return 0.4 * z**2 / (1 + z**2)

    expected = (near(0.336) + 0.5 + 0.5 * near(0.326) + 14) / 16
    assert cost.item() == pytest.approx(expected, abs=2e-7)
    assert 0 < cost < 1


def test_wall_contact_and_interstep_grazing():
    r, tags = _fixture([[4.8, 1]], agent=(4.805, 0, 0))
    mode = _modes(1)
    wall, counts = p.loss(mode, p.prepare(r, tags, WALLS), torch.tensor([0]))
    assert counts.tolist() == [32, 4, 2, 2, 28]
    wall.backward()
    assert mode.grad[1, 0, 0] > 0
    # Full relative displacement is .035 m in .05 s. Both endpoints are
    # outside .3304, yet the relative chord passes inside the actual radius.
    assert math.hypot(0.0175, 0.32995) > 0.3304
    t = [[[0.0175, 0.32995]]] + [[[0.0075, 0.32995]]] * 32
    r, tags = _fixture(t, previous=(0.5, 0))
    r.speed_group[1:] = 0
    _, counts = p.loss(_modes(1, v=0.5), p.prepare(r, tags, WALLS), torch.tensor([0]))
    assert counts.tolist() == [1, 1, 1, 1, 0]


def test_minibatch_reordering_directions_and_central_differences():
    r, tags = _fixture([[0.55, 0], [1.85, 0], [0.80, 0.80], [0.80, -0.80]])
    r.speed_group[:, 1:3] = torch.tensor([2, 3], dtype=torch.uint8)
    data = p.prepare(r, tags, WALLS)
    mode = _modes(4)
    rows = torch.tensor([3, 1, 0, 2])
    val, counts = p.loss(mode, data, rows)
    assert counts.tolist() == [128, 128, 8, 0, 0]
    val.backward()
    assert mode.grad[0, 2, 0] > 0 and mode.grad[0, 1, 0] < 0  # slow down near, catch up far
    assert mode.grad[0, 0, 1] > 0 and mode.grad[0, 3, 1] < 0  # right then left
    assert torch.isfinite(mode.grad).all()
    for step, row, axis in [(0, 0, 1), (4, 1, 0), (6, 2, 0), (19, 3, 1), (31, 2, 0), (9, 0, 0)]:
        step_size = 1e-5
        delta = torch.zeros_like(mode)
        delta[step, row, axis] = step_size
        with torch.no_grad():
            hi = p.loss(mode + delta, data, rows)[0]
            lo = p.loss(mode - delta, data, rows)[0]
        assert mode.grad[step, row, axis].item() == pytest.approx(
            ((hi - lo) / (2 * step_size)).item(), abs=1e-9, rel=1e-6
        )
    # A batch permutation only permutes gradients, not the scalar or counts.
    reference, stats = p.loss(mode, data, torch.arange(4))
    torch.testing.assert_close(reference, val)
    assert torch.equal(stats, counts)


def test_zero_eligible_and_neutral_band_have_no_gradient():
    r, tags = _fixture([[1, 0], [0.4, 0]], dtype=torch.float32)
    r.speed_group[:, 1] = 0
    for row, total in ((0, 32), (1, 0)):
        mode = _modes(1, dtype=torch.float32)
        val, stats = p.loss(mode, p.prepare(r, tags, WALLS), torch.tensor([row]))
        assert stats[0].item() == total and val.item() == 0
        val.backward()
        assert torch.equal(mode.grad, torch.zeros_like(mode))


def test_zero_distance_and_rear_axis_are_finite():
    xy = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], requires_grad=True)
    yaw = torch.tensor([0.0, math.pi, -math.pi], requires_grad=True)
    target = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    cost = p._cost(xy, yaw, target, xy.new_tensor(WALLS).view(2, 2))
    cost.sum().backward()
    assert torch.isfinite(cost).all() and ((cost >= 0) & (cost <= 1)).all()
    assert torch.isfinite(xy.grad).all() and torch.isfinite(yaw.grad).all()
    torch.testing.assert_close(cost[1], cost[2])


def test_reject_attached_corrupt_or_misaligned_training_data():
    r, tags = _fixture([[1, 0]])
    for key in ("features", "last_features", "code"):
        field = getattr(r, key)
        field.requires_grad_(True)
        with pytest.raises(ValueError):
            p.prepare(r, tags, WALLS)
        field.requires_grad_(False)
    with pytest.raises(ValueError):
        p.prepare(r, tags, (1, 1, -1, -1))
    with pytest.raises(ValueError):
        p.prepare(r, torch.zeros_like(tags), WALLS)
    r.last_features[0, 23] = 0
    with pytest.raises(ValueError):
        p.prepare(r, tags, WALLS)
    r.last_features[0, 23] = float("nan")
    with pytest.raises(ValueError):
        p.prepare(r, tags, WALLS)


def test_saturated_sequence_backpropagates_only_through_physically_effective_requests():
    r, tags = _fixture([[1, 0]])
    g = p.prepare(r, tags, WALLS)
    start = torch.zeros(1, 16, dtype=torch.bool)
    start[:, [0, 8]] = True
    prev = torch.zeros(1, 16, 2, dtype=torch.double)
    cmd = torch.tensor([[[0.48, 1.4]] * 16], dtype=torch.double)
    cmd[0, 0] = cmd.new_tensor([0.02, 0.04])
    cmd.requires_grad_()
    applied = p._apply(cmd, prev, start, g.limits)
    # t=1..7 are on the moving slew boundary, inherited from the first control.
    applied[:, 7].sum().backward()
    assert cmd.grad[0, 0].tolist() == [1.0, 1.0]
    assert cmd.grad[:, 1:].count_nonzero() == 0
    # After the restart a fully clipped interval has no direct policy derivative.
    cmd.grad = None
    p._apply(cmd, prev, start, g.limits)[:, 15].sum().backward()
    assert cmd.grad.count_nonzero() == 0


def test_true_state_changes_only_cost_not_actions_or_teacher_data():
    far, tags = _fixture([[1.8, 0]])
    near, _ = _fixture([[0.5, 0]])
    mode = _modes(1)
    before = mode.detach().clone()
    snapshots = []
    for r in (far, near):
        r.speed_label = torch.full((32, 1), 0.18)
        r.turn_label = torch.zeros(32, 1)
        frozen = {key: x.clone() for key, x in vars(r).items()}
        val, _ = p.loss(mode, p.prepare(r, tags, WALLS), torch.tensor([0]))
        snapshots.append((val.item(), torch.autograd.grad(val, mode)[0]))
        assert all(torch.equal(getattr(r, key), x) for key, x in frozen.items())
        assert torch.equal(mode, before)
    assert snapshots[0][0] != snapshots[1][0]
    assert snapshots[0][1][0, 0, 0] < 0 < snapshots[1][1][0, 0, 0]
    assert torch.equal(near.code, far.code)


def test_no_scalar_readback_in_minibatch_and_strict_index_alignment(monkeypatch):
    r, tags = _fixture([[1, 1], [0.5, 0]], dtype=torch.float32)
    data = p.prepare(r, tags, WALLS)
    rows = torch.tensor([1, 0])
    mode = _modes(2, dtype=torch.float32)
    with pytest.raises(ValueError):
        p.loss(mode, data, rows[:1])
    with pytest.raises(ValueError):
        p.loss(mode, data, rows.float())

    def forbidden(*args, **kwargs):
        raise AssertionError("per-minibatch CPU sync")

    with monkeypatch.context() as m:
        for method in ("item", "__bool__", "__float__", "__int__", "tolist", "cpu"):
            m.setattr(torch.Tensor, method, forbidden)
        value, stats = p.loss(mode, data, rows)
    assert value.requires_grad and stats.dtype == torch.int64 and stats.shape == (5,)
