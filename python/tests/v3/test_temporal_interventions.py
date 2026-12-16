"""Regression tests for secondary localization, sensory eligibility and the CPU trial."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from scripts.v3.temporal_credit import backward, rank_edges, reciprocal, secant
from scripts.v3.temporal_fade import coverage, eligible, summarize
from scripts.v3.temporal_transfer import sensor_checks
from scripts.v3.temporal_trial import Window, draws, extract, pair, temporal_loss, validate_gate


def test_secants_cover_equal_endpoints_and_saturating_features():
    x = torch.tensor([[0.0, 1.0, -1.0, 0.0, -1.0, -2.0]])
    m = secant(x, x.tanh(), lambda z: 1 - z.tanh().square())
    assert m[0, 0] == 1
    a, b = x.chunk(2, -1)
    torch.testing.assert_close(m * (a - b), a.tanh() - b.tanh())


def test_exact_signed_recurrence_including_memory_leak_and_inhibition():
    w = np.array([[0.0, -0.7], [0.4, 0.0]])
    start = np.array([[1.0, 2.0], [-1.0, -2.0]])
    slope = [np.full_like(start, x) for x in (0.6, 0.4)]
    decay = np.array([[0.3], [0.95]])
    step = 1 - decay
    v = start
    rates = []
    for x in slope:
        rates.append(v * x)
        v = decay * v + step * (w @ rates[-1])
    flow = (slope, rates, {2: np.ones((1, 2))}, None, decay, step)
    node, edges = backward(
        flow,
        csr_matrix(w.T),
        np.array([1]),
        start,
        np.array([1, 0]),
        np.array([0, 1]),
        np.array([-0.7, 0.4]),
        [slice(0, 1), slice(1, 2)],
    )
    np.testing.assert_allclose(node.sum(1), v[1])
    np.testing.assert_allclose(edges[:, 0] * 2, edges[:, 1])


def test_reciprocal_rank_excludes_self_loops_and_return_arm():
    graph = SimpleNamespace(
        n_nodes=4,
        pre=np.array([0, 1, 1, 2, 3, 0]),
        post=np.array([1, 0, 2, 1, 3, 3]),
        type_index=np.array([0, 0, 0, 1]),
        type_names=np.array(["x", "y"]),
    )
    mask = reciprocal(graph)
    assert mask.tolist() == [True] * 4 + [False, False]
    group = rank_edges(graph, np.flatnonzero(mask), np.array([0.1, 0.2, 0.4, 0.3]))[0]
    assert group["available"] == 4 and group["slots"] == [2, 1]


def odor_record():
    x = np.zeros((20, 1, 2))
    x[:10, 0] = [0.01, 0.006]
    x[10:19, 0] = [0.004, 0.002]
    x[-1, 0] = [0.001, 0.0]
    return x, np.ones((20, 1), bool)


def test_raw_odor_floor_and_eligibility_do_not_require_future_survival():
    x, g = odor_record()
    end, step, lane, side = eligible(x, g, g)
    assert (end[0], step[0], lane[0], side[0]) == (9, 19, 0, 1)
    x[-1, 0, 0] = 0.00101
    assert not len(eligible(x, g, g)[0])
    x, g = odor_record()
    x[9, 0] = [0.0, 0.01]
    assert not len(eligible(x, g, g)[0])
    x, g = odor_record()
    g[4] = False
    assert not len(eligible(x, g, g)[0])


def test_case3_exclusion_and_missing_support():
    x, g = odor_record()

    def pad(data):
        return torch.from_numpy(
            np.concatenate((np.zeros((160, *data.shape[1:]), data.dtype), data))
        )

    case = pad(np.where(x.max(-1) > 0.001, 1, 2))
    inputs = (torch.zeros(180, 1, 298), pad(x), pad(g), pad(g), pad(g), case, [123])
    assert len(extract(*inputs)) == 1
    case[-2, 0] = 3
    assert not extract(*inputs)
    rows = [dict(id=i, side=1, history=1.0, action=0.0) for i in range(24)]
    assert not summarize(rows)["passes"]
    for i in range(4):
        rows[i]["side"] = -1
    assert summarize(rows)["passes"]
    assert not summarize(rows[:11])["passes"]


def test_shared_current_and_equal_wind_in_training_pair():
    x = torch.arange(64 * 2 * 298).reshape(64, 2, 298).float()
    a, b = pair(x).chunk(2, 1)
    torch.testing.assert_close(a, x)
    assert torch.equal(b[-10:], x[-10:])
    assert torch.equal(b[:-20], x[:-20])
    assert torch.equal(b[:, :, 292:], x[:, :, 292:])
    assert torch.equal(b[:, :, :288], x[:, :, :288])
    assert torch.equal(b[-20:-10, :, 288:290], x[-20:-10, :, 290:292])
    with pytest.raises(ValueError):
        pair(x[1:])


def test_latent_pair_sign_gradient_does_not_vanish_for_wrong_saturated_turn():
    z = torch.tensor([-50.0, 50.0, -50.0, 50.0], requires_grad=True)
    s = torch.tensor([1.0, -1.0])
    temporal_loss(z, s).backward()
    assert (z.grad[:2] * s < 0).all() and (z.grad[2:] * s > 0).all()
    assert temporal_loss(torch.tensor([1.0, -1.0, 0.0, 0.0]), s) == 0
    assert temporal_loss(torch.tensor([1.0, -1.0, 1.0, -1.0]), s) > 0


def test_sampling_is_reproducible_and_balanced_by_side_and_episode():
    rows = [Window(torch.tensor([]), 1 if j % 2 else -1, j) for j in range(12) for _ in range(2)]
    schedule = draws(rows)
    assert draws(rows) == schedule and len(schedule) == 24
    for batch in schedule:
        assert sum(rows[k].sign for k in batch) == 0
        assert len({rows[k].episode for k in batch}) == 8


def test_stale_eligibility_summary_or_other_dataset_cannot_start_trial(monkeypatch, tmp_path):
    from scripts.v3 import temporal_trial as t

    gate = tmp_path / "gate.json"
    gate.write_text('{"records":{},"results":{"mechanism":{"all":{"passes":true}}}}')
    monkeypatch.setattr(t, "autonomous", lambda *_: ({}, {}))
    with pytest.raises(ValueError, match="not reproduced"):
        validate_gate(gate, tmp_path, tmp_path)


def test_lead_coverage_counts_each_episode_once_and_splits_potential_harm():
    event = dict(first=dict(confirm=10, eligible=True, lead=20), base=dict(range_bin=30))
    row = dict(id="one", t=20, off=True, history=1.0, action=0.0)
    a = coverage([row, row, dict(row, t=21, history=0.0, action=1.0)], {"one": event}, wide=False)
    assert a["helpful"] == 1 and not a["harmful"]
    b = coverage([row, dict(row, t=21, history=0.0, action=1.0)], {"one": event}, wide=True)
    assert b["helpful"] == b["harmful"] == b["overlap"] == 1


def test_last_observed_side_includes_only_recent_detections():
    h = np.zeros((3, 40, 8))
    h[0, 25, 6:8] = 1
    h[1, 19, 6:8] = 1
    h[2, 39, 6:8] = [1, -1]
    cues, where = sensor_checks(dict(sensor=h, action=np.zeros((3, 2))))
    assert cues["last_odor"].tolist() == [1, 0, -1]
    assert where["recent_loss"].tolist() == [True, False, False]
    assert where["absent"].tolist() == [False, True, False]


def test_fixed_arm_can_trade_success_for_contact_without_changing_exposure():
    from scripts.v3.temporal_closed import compare

    before = {
        str(i): dict(
            scenario="noise",
            motion="curved" if i < 32 else "wander",
            seed=i,
            tracked=1000,
            steps=1200,
            outcome="success",
        )
        for i in range(64)
    }
    after = {key: dict(row) for key, row in before.items()}
    after["11"].update(tracked=10, steps=25, outcome="target")
    after["51"].update(tracked=800, outcome="too_far")
    x = compare(before, after, "noise")
    assert x["a3"]["success"] == 64 and x["tau"]["success"] == 62
    assert x["tau"]["collision"] == x["tau"]["far"] == 1
    assert x["estimates"]["success"]["delta"] == -2 / 64
    assert x["tau"]["tracking"] == pytest.approx((62000 + 10 + 800) / (1200 * 64))
    after["0"]["motion"] = "wander"
    with pytest.raises(ValueError, match="identity"):
        compare(before, after, "noise")


def test_independent_evaluation_ranges_do_not_overlap_collection():
    from scripts.v3.circuit_world import episode_numbers, settings
    from scripts.v3.temporal_closed import MOTIONS, roster
    from scripts.v3.temporal_rollout import OFFSETS

    assigned = set()
    for motion in MOTIONS:
        for panel in ("hidden", "visible"):
            numbers, scenes = roster(panel, motion)
            assert len(set(numbers)) == len(scenes) == 64 and not assigned.intersection(numbers)
            assigned.update(numbers)
        collect = episode_numbers(settings()[0], "collect", 1, OFFSETS["collect"][motion], 64)
        assert not assigned.intersection(collect)
        assigned.update(collect)
    assert len(assigned) == 384


def test_actuator_components_are_evaluated_only_at_valid_observable_cues():
    from scripts.v3.odor_timing import START, STOP
    from scripts.v3.temporal_fade import trajectory_components

    n = STOP
    x, g = odor_record()
    d = {
        key: np.zeros((n, 1, width))
        for key, width in (
            ("raw_odor", 2),
            ("sensor", 10),
            ("kinematics", 4),
            ("action", 2),
            ("dn", 2),
        )
    }
    d["live"] = np.zeros((n, 1), bool)
    d["seed"] = np.array([7])
    d["live"][START : START + 20] = g
    d["sensor"][..., 8] = 1
    d["raw_odor"][START : START + 20] = x
    d["dn"][..., 0] = 0.2
    d["action"][..., 1] = 1.5 * np.tanh(0.4)
    r = SimpleNamespace(
        rate_mean=torch.zeros(2),
        rate_scale=torch.ones(2),
        steer_means=torch.tensor([[1.0], [-1.0]]),
        steer_weight=torch.tensor([2.0]),
        turn_bias=0.0,
        steer_types=("ref",),
    )
    p = SimpleNamespace(contract=SimpleNamespace(omega_max=1.5), readout=r)
    v = trajectory_components(p, d)
    np.testing.assert_allclose(v["7"]["latent"], [0.4] * 3)
    d["action"][START + 19, 0, 1] = 0.0
    with pytest.raises(ValueError, match="decomposition"):
        trajectory_components(p, d)
    d["live"][:] = False
    assert not trajectory_components(p, d)


def test_reverse_control_changes_only_past_sensory_order():
    from scripts.v3.temporal_order import counterfactual

    x = torch.arange(40 * 2 * 298).reshape(40, 2, 298)
    x[..., 296:] = 1
    live = torch.ones(2, dtype=torch.bool)
    y = counterfactual(x, live)
    assert torch.equal(y[-1], x[-1]) and torch.equal(y[..., :288], x[..., :288])
    assert torch.equal(y[..., 294:], x[..., 294:]) and torch.equal(
        y[0, :, 288:294], x[-2, :, 288:294]
    )
    assert torch.equal(y.sum(0), x.sum(0)) and torch.equal(counterfactual(y, live), x)
    x[8, 0, -1] = 0
    with pytest.raises(ValueError, match="missing channels"):
        counterfactual(x, live)


def test_equal_input_differences_are_signed_per_episode():
    from scripts.v3.temporal_order import table

    x = np.zeros((15, 128, 12))
    m = np.zeros((15, 128, 4))
    m[..., 1:] = np.array([1.0, -1.0, 1.0])
    m[7:, :, 1:] *= -1
    x[..., 1] = m[..., 1]
    x[..., 0] = 0.2 + 0.05 * m[..., 3]
    y = x.copy()
    y[..., 1] *= -1
    y[..., 0] = 0.2
    entry = table(dict(original=x, reverse=y, movement=m, live=np.ones((15, 128), bool)))
    assert entry["side"]["difference"] == 1
    assert entry["gap"]["difference"] == pytest.approx(0.1)
    assert entry["outward"]["difference"] == pytest.approx(0.1)
    assert entry["absolute_change"] == pytest.approx([0.05, 2.0])


def test_native_three_axis_replay_keeps_frozen_readout_batch_axis():
    from scripts.v3.temporal_transfer import native_commands

    def readout(x):
        assert x.ndim == 2
        return torch.stack((x[:, 0], x[:, 9]), dim=1)

    policy = SimpleNamespace(
        readout=readout, _distribution=lambda x: SimpleNamespace(mode=lambda: x)
    )
    raw = torch.arange(5 * 9 * 10).reshape(5, 9, 10)
    expected = raw[..., [0, 9]]
    assert torch.equal(native_commands(policy, raw), expected)
    with pytest.raises(ValueError):
        native_commands(policy, raw[..., :7])


def test_all_factorial_swaps_preserve_other_input_blocks():
    from scripts.v3.temporal_exchange import intervention

    x = torch.arange(20 * 3 * 298).reshape(20, 3, 298)
    for i in range(8):
        y = intervention(x, i)
        assert torch.equal(intervention(y, i), x)
        assert torch.equal(x[:, :, :288], y[:, :, :288])
        assert torch.equal(x[:, :, 294:], y[:, :, 294:])
    assert torch.equal(intervention(x, 1)[10:], x[10:])
    assert torch.equal(intervention(x, 2)[:10], x[:10])
    assert torch.equal(intervention(x, 4)[:, :, :292], x[:, :, :292])


def test_exchange_effects_separate_an_interaction_from_a_main_effect():
    from scripts.v3.temporal_exchange import effects, repeated

    coded = np.array([[(-1 if i & b else 1) for i in range(8)] for b in (1, 2, 4)])
    x = 3 * coded[0] + 4 * coded[1] + 5 * coded[2] + 2 * coded[0] * coded[2]
    terms = effects(x[None, :])
    assert [terms[k][0] for k in ("history", "tail", "wind")] == [6, 8, 10]
    assert terms["history_alone"][0] == 10
    assert terms["wind_alone"][0] == 14
    assert repeated(np.array([1.0, 2.0, 3.0]), np.array([1, 1, 4])).tolist() == [1.5, 3.0]
    with pytest.raises(ValueError):
        effects(np.ones(7))


def test_first_return_partition_counts_leak_between_hops_only_once():
    from scipy.sparse import csr_matrix

    from scripts.v3.temporal_returns import partition

    matrix = csr_matrix(np.array([[0.0, -0.2], [0.4, 0.0]]))
    src, dst = np.array([0, 1]), np.array([1, 0])
    v = np.array([[1.0, -1.0], [0.0, 0.0]])
    leak = np.full((2, 1), 0.5)
    for n in (1, 2, 3, 4, 5):
        direct, pure, rest, per, error = partition(
            matrix,
            src,
            dst,
            np.array([0.4, -0.2]),
            np.array([0]),
            v,
            [np.ones_like(v)] * n,
            {n: np.ones((1, 2))},
            leak,
            1 - leak,
        )
        exact = np.linalg.matrix_power(0.5 * np.eye(2) + 0.5 * matrix.toarray(), n) @ v
        assert error < 1e-12
        np.testing.assert_allclose(direct, exact[0])
        np.testing.assert_allclose(pure, 0.5**n * v[0])
        np.testing.assert_allclose(rest, 0, atol=1e-15)
        np.testing.assert_allclose(per[0], 0)
        np.testing.assert_allclose(per[1], direct - pure, atol=1e-15)
        if n == 3:
            assert per[1, 0] == pytest.approx(-0.03)


def test_a_longer_cycle_does_not_count_as_a_direct_return():
    from scipy.sparse import csr_matrix

    from scripts.v3.temporal_returns import partition, partners

    matrix = csr_matrix(np.roll(np.eye(3), 1, axis=0))
    v = np.array([[1.0], [0.0], [0.0]])
    empty = np.empty(0, dtype=np.int64)
    whole, pure, other, edges, _ = partition(
        matrix,
        empty,
        empty,
        np.array([]),
        np.array([0]),
        v,
        [np.ones_like(v)] * 3,
        {3: np.ones((1, 1))},
        np.zeros_like(v),
        np.ones_like(v),
    )
    assert whole.item() == other.item() == 1 and pure.item() == 0 and len(edges) == 0
    with pytest.raises(ValueError, match="return|pair"):
        partners(np.array([0]), np.array([1]), 3)
