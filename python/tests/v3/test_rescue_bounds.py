"""Checks independent of training, using built-in synthetic trajectories only."""

import numpy as np
import pytest

from scripts.v3.rescue_bounds import cumulative_limit, deadlines, limits, unavoidable


def test_prefix_includes_decisions_strictly_before_cutoff():
    rows = [
        {"scenario": "occlusion" if i < 64 else "normal", "success": i >= 3} for i in range(256)
    ]
    t = {
        "tracked": np.ones((256, 1200), bool),
        "collision": np.zeros((256, 1200), bool),
        "d": np.ones((256, 1200)),
        "bearing": np.zeros((256, 1200)),
        "applied": np.zeros((256, 1200, 2)),
    }
    t["tracked"][:2, :241] = False
    t["tracked"][3, :240] = False
    t["collision"][1, 100] = True
    t["collision"][2, 1199] = True
    exact, tight = limits(t, rows)
    assert np.array_equal(exact, tight)
    assert exact[[0, 100, 101, 240, 241, 1199, 1200]].tolist() == [64, 64, 63, 63, 62, 62, 61]
    # To take the count to 63, at least one rescue must begin by 240,
    # and the second one can change as late as the final decision.
    assert deadlines(exact, 63, 0)["last_index"] == [240, 1199]
    assert deadlines(exact, 63, 1)["last_index"] == [100, 240, 1199]
    assert deadlines(exact, 63, 2)["last_index"] == [-1, 100, 240, 1199]
    assert deadlines(exact, 61, 0)["last_index"] == []


def test_forward_only_and_target_bearing():
    vel = np.zeros((5, 2))
    d = np.array([1.0, 3.0, 2.1, 0.01, 1.0])
    b = np.array([0.0, 0.0, np.pi, np.pi, 0.0])
    k = np.array([1, 1, 10, 1, 40])
    assert unavoidable(d, b, vel, k).tolist() == [False, True, True, False, False]


def test_cannot_rescue_by_truncating_remaining_horizon():
    c = np.ones(1201, dtype=int) * 35
    c[752 + 1 :] = 31
    c[1000:] = 28
    assert deadlines(c, 35, 0)["before_reappearance"] == 4
    assert deadlines(c, 35, 0)["last_index"] == [752] * 4 + [999] * 3
    assert deadlines(c, 35, 2)["before_reappearance"] == 6
    with pytest.raises(ValueError):
        deadlines(c[::-1], 35, 0)


@pytest.mark.parametrize("rate,limit", [(1, 0.5), (3, 1.5)])
def test_clipped_acceleration_envelope(rate, limit):
    n = np.arange(40)
    initial = np.linspace(-limit, limit, len(n))
    actual = cumulative_limit(initial, n, rate, limit)
    reference = [
        0.05 * sum(min(limit, abs(x) + i * (rate * 0.05 + 1e-6)) for i in range(1, j + 1))
        for j, x in zip(n, initial, strict=True)
    ]
    np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0)
