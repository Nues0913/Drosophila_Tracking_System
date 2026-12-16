"""Angular displacements use the original sightline, not a recomputed reward."""

import numpy as np
import pytest

from scripts.v3.temporal_angles import DT, angles, first_feasible, score


def test_turning_away_from_a_fixed_direction_is_signed_and_symmetric():
    t = np.arange(21) * DT
    x = angles(0.91 + 0.30 * t, np.full(20, -0.30))
    y = angles(-0.91 - 0.30 * t, np.full(20, 0.30))
    assert x == y
    assert x["heading_deg"] == pytest.approx(-np.degrees(0.30))
    assert x["line_deg"] == pytest.approx(0, abs=1e-9)
    assert x["change_deg"] == pytest.approx(x["absolute_deg"])
    assert x["turn_away"] and x["feasible"] and not x["crosses"]


def test_wrap_around_180_is_not_recovery():
    x = np.deg2rad(np.linspace(175, 185, 21))
    w = (x + np.pi) % (2 * np.pi) - np.pi
    q = angles(w, np.zeros(20))
    assert q["crosses"] and not q["feasible"]
    assert q["absolute_deg"] == pytest.approx(0, abs=1e-8)
    assert q["change_deg"] == pytest.approx(10)


def test_recovery_checks_interval_connectivity_and_five_consecutive_samples():
    # Two large alternating directions are reachable separately but not in sequence.
    xs = np.array([2, 1, -1, 1, -1, 1], float)
    efforts = np.array([0.7, 0.01, 0.01, 0.01, 0.01])
    assert first_feasible(xs, efforts) is None
    assert first_feasible(abs(xs), efforts) == 5
    assert first_feasible(abs(xs)[:-1], efforts[:-1]) is None
    assert first_feasible(2 * np.pi + abs(xs), efforts) == 5
    with pytest.raises(ValueError):
        first_feasible(xs, -efforts)


def test_range_tie_not_counted_even_if_first_second_accounting_needs_it():
    # The only attainable confirmation is exactly the range crossing at t=20.
    w = np.zeros((26, 2))
    w[15, 1] = -0.6
    b = np.full(26, 0.8)
    b[16:] = 0.83
    record = {
        "base": {"steps": 26, "range_bin": 20},
        "first": {
            "confirm": 0,
            "eligible": True,
            "lead": 20,
            "response": {"applied": -0.03, "n": 20},
        },
    }
    assert angles(b[:21], w[:20, 1])["earliest"] == 20
    q = score(b, w, record)
    assert q["horizon"] == 19 and not q["feasible"]
    assert q["change_deg"] == pytest.approx(np.degrees(0.03))
