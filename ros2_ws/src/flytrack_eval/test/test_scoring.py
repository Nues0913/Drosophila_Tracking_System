"""Numerical scoring checks independent of a ROS graph."""

import pytest
from flytrack_core.metrics import EpisodeMetrics
from flytrack_eval.scoring import fixed_score, paired_poses, planned_samples, sample_coverage


def test_pose_skew_limit_is_half_a_control_interval_and_stamps_cannot_be_reused():
    t = 50_000_000_000
    limit = 25_000_000

    def valid(agent, target, previous=None, dt=0.05):
        return paired_poses((agent, target), previous, t, t - 500_000_000, 0.2, dt)

    assert valid(t, t - limit) and valid(t - limit, t)
    assert not valid(t, t - limit - 1) and not valid(t - limit - 1, t)
    assert not valid(t, t - 150_000_000)
    assert valid(t, t - 30_000_000, dt=0.06)
    assert not valid(t + 1, t) and not valid(t - 200_000_001, t - 200_000_001)
    old = (t - 10, t - 20)
    assert not valid(t - 10, t, old) and not valid(t, t - 20, old)
    assert not valid(t - 11, t - 19, old)
    assert valid(t, t, old)


@pytest.mark.parametrize(
    "observed,tracked,hit,success",
    [
        (1140, 912, False, False),
        (1140, 960, False, True),
        (1200, 959, False, False),
        (1200, 1200, True, False),
        (120, 120, True, False),
    ],
)
def test_fixed_horizon_preserves_missing_and_collision_penalties(observed, tracked, hit, success):
    metrics = EpisodeMetrics()
    for i in range(observed):
        metrics.append(1.0, 0.0 if i < tracked else 2.0, 0.0, hit and i == observed - 1)
    values = metrics.result()
    score = fixed_score(values, planned_samples(60.0, metrics.dt), metrics.success_fraction)
    assert score["scoring_samples"] == 1200
    assert score["tracked_samples"] == tracked and score["within_distance_samples"] == observed
    assert score["tracked_fraction"] == tracked / 1200
    assert score["within_distance_fraction"] == observed / 1200
    assert score["success"] == float(success)
    assert values["samples"] == observed


def test_invalid_plans_or_excess_samples_cannot_pass():
    for duration in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            planned_samples(duration, 0.05)
    with pytest.raises(ValueError):
        fixed_score({"samples": 1201}, 1200, 0.8)


def test_only_a_terminal_collision_shortens_the_coverage_window():
    assert sample_coverage(120, 60, 6, 0.05, True) == (6, 120, 1.0)
    assert sample_coverage(114, 60, 6, 0.05, True) == (6, 120, 0.95)
    assert sample_coverage(120, 60, 6, 0.05, False) == (60, 1200, 0.1)
    assert sample_coverage(1140, 60, 60, 0.05, False) == (60, 1200, 0.95)
