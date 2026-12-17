"""Independent small-system checks for the mathematical (real-valued) comparison law."""

from decimal import Decimal, localcontext
from fractions import Fraction as F

import numpy as np
import pytest

from scripts.v3.memory_certificate import (
    GRID,
    MAXIMUM,
    STATE,
    ceiling,
    decay_grid,
    invariant,
    nonnegative_matrix,
    outward,
    propagate,
    recurrent,
)


@pytest.mark.parametrize("tau", [0.01, 0.0101, 0.015, 0.2, 1.0, 2.3397130966, 10.0])
def test_exponential_is_enclosed(tau):
    a, u = decay_grid(tau)
    with localcontext() as ctx:
        ctx.prec = 60
        ref = (-Decimal(".01") / Decimal.from_float(tau)).exp()
        assert Decimal(1) - Decimal(u) / GRID <= ref <= Decimal(a) / GRID
    assert 0 <= a + u - GRID <= 2


def test_below_minimum_rejected():
    with pytest.raises(ValueError):
        decay_grid(0.00999)


def test_invariant_and_forced_fading_signed_system():
    # Two distinct inputs. Their voltage distance is bounded despite opposite signs
    # and a nonlinear activation. Compute the small system without sparse algebra.
    vals = np.array([-0.222, 0.15, 0.55, -0.13], dtype=np.float32)
    signed = vals.astype(np.float64).reshape(2, 2)
    a, row = nonnegative_matrix([0, 0, 1, 1], [0, 1, 0, 1], vals, 2)
    drive = np.eye(2, dtype=np.int64) * STATE
    box, _ = invariant(a, row, drive)
    exact = np.linalg.inv(np.eye(2) - np.abs(signed))
    assert (box / STATE >= exact - 1e-14).all()
    assert np.max(box / STATE - exact) < 1e-6
    r = np.array([decay_grid(x) for x in (0.035, 0.2)], dtype=np.int64)
    alpha = np.exp(-0.01 / np.array([[0.035], [0.2]]))
    pos = neg = np.array([[0.4, 0.2], [-0.2, 0.1]])
    reached = np.zeros_like(box)
    for t in range(301):
        inject = t < 97
        z = np.eye(2) * np.cos(t * 0.3) if inject else np.zeros((2, 2))
        pos = alpha * pos + (1 - alpha) * (signed @ np.logaddexp(0, pos) + 0.5 * z)
        neg = alpha * neg + (1 - alpha) * (signed @ np.logaddexp(0, neg) - 0.5 * z)
        reached = propagate(a, row, r[:, :1], r[:, 1:], reached, drive if inject else None)
        if not inject:
            box = propagate(a, row, r[:, :1], r[:, 1:], box)
        assert np.all(np.abs(pos - neg) <= reached / STATE)
        assert np.all(np.abs(pos - neg) <= box / STATE)
    assert (reached / STATE).max() < 0.002


def test_fixed_point_is_not_assumed():
    a, row = nonnegative_matrix([0], [0], np.array([1], np.float32), 1)
    with pytest.raises(ValueError, match="no comparison"):
        invariant(a, row, np.array([1], dtype=np.int64))


def test_rounding_overflow_and_invalid_precision_fail():
    with pytest.raises(ValueError):
        outward(np.array([MAXIMUM], dtype=np.int64))
    with pytest.raises(ValueError):
        nonnegative_matrix([0], [0], np.array([0.5]), 1)
    a, row = nonnegative_matrix([0], [0], np.array([0.8], np.float32), 1)
    with pytest.raises(ValueError):
        recurrent(a, row, np.array([2**50], dtype=np.int64))
    assert ceiling([F(1, 3)], np.array([STATE])) == 333333334


def test_unbounded_large_drive_hits_checked_overflow():
    a, row = nonnegative_matrix([0], [0], np.array([1], np.float32), 1)
    with pytest.raises(ValueError, match="sparse overflow"):
        invariant(a, row, np.array([STATE], dtype=np.int64))
