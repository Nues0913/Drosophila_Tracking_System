"""Offline-only tests for the revised performance-first decision."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from scripts.v3.step2_report import plan_resampling
from scripts.v3.wave2_report import SEED, contact_metrics, judge, paired_outcomes, saturation


def test_both_wind_checks_supplement_all_six_and_never_replace_them():
    checks = dict.fromkeys(range(6), True)
    changes = {k: dict(success_pp=0.78125, collision_pp=0.0) for k in ("1000", "89600")}
    assert judge(checks, changes)
    for key in checks:
        assert not judge({**checks, key: False}, changes)
    for key in changes:
        for metric, value in (("success_pp", 0.0), ("collision_pp", 0.78125)):
            bad = deepcopy(changes)
            bad[key][metric] = value
            assert not judge(checks, bad)
    with pytest.raises(ValueError):
        judge(checks, {"1000": changes["1000"], "76300": changes["89600"]})


def test_bias_and_gain_projection_reference_is_the_original_model():
    original = torch.tensor([0.01, 0.2, -0.05])
    x = original + torch.tensor([0.0, -0.01, 0.0099])
    result = saturation(x, original, 0.01)
    assert result["at_limit"] == 1 and result["n"] == 3
    with pytest.raises(ValueError):
        saturation(x + 0.05, original, 0.01)
    with pytest.raises(ValueError):
        saturation(x * torch.nan, original, 0.01)


def test_new_plan_reproducible_separate_from_previous_reports():
    a, b = plan_resampling(), plan_resampling(SEED)
    for m in ("curved", "wander"):
        np.testing.assert_array_equal(a[m], plan_resampling(20261215)[m])
        np.testing.assert_array_equal(b[m], plan_resampling(20261216)[m])
        assert b[m].shape == (10000, 64) and (b[m].sum(1) == 64).all()
        assert not np.array_equal(a[m], b[m])


def test_early_stop_preserves_denominators_and_baseline_cohort():
    rows = [
        dict(
            world="wind",
            scenario="occlusion",
            motion=m,
            seed=i,
            steps=1200,
            collision=False,
            outcome="success",
            contact_phase=None,
        )
        for i in range(64)
        for m in ("curved", "wander")
    ]
    for k in (0, 1):
        rows[k].update(outcome="target", contact_phase="during", steps=260, collision=True)
    tracked = np.ones((128, 1200), dtype=bool)
    tracked[0, :20] = False
    tracked[1, :21] = False
    tracked[:2, 259:] = False
    cmd = np.zeros((128, 1200, 2))
    cmd[:2, 240:260, 0] = 0.23
    contact_metrics(rows, dict(tracked=tracked, command=cmd))
    assert rows[0]["untracked_before_end"] == 20
    assert rows[1]["untracked_before_end"] == 21
    new = deepcopy(rows)
    new[0].update(outcome="success", collision=False)
    new[2].update(outcome="too_far")
    result = paired_outcomes(rows, new)
    assert result["well_tracked_to"] == {"success": 1}
    assert result["contact_last_second_m_s"] == pytest.approx(0.23)
    assert result["lost"] == result["gained"] == 1
    with pytest.raises(ValueError):
        paired_outcomes(rows, new[1:])
