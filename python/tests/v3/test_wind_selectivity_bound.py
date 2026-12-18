"""Exact and adversarial tests for the response separation inequality."""

import itertools
from fractions import Fraction

import numpy as np
import pytest

from scripts.v3.wind_selectivity_bound import (
    DIRECTIONS,
    REQUESTS,
    inspect,
    integers,
    margin,
    support,
)


@pytest.mark.parametrize("n", [1, 3, 5])
@pytest.mark.parametrize("direction", list(DIRECTIONS.values()))
def test_extreme_matches_exact_vertices(n, direction):
    rng = np.random.default_rng(19071 + n)
    m = rng.standard_normal((3, n))
    lower = rng.uniform(-2, 0.1, n)
    upper = lower + rng.uniform(0.1, 0.9, n)
    bound = support(m, direction, lower, upper)
    competitors = []
    for vertex in itertools.product(*zip(lower, upper, strict=True)):
        competitors.append(
            sum(
                direction[i] * Fraction(float(m[i, j])) * Fraction(float(vertex[j]))
                for i, j in itertools.product(range(3), range(n))
            )
        )
    assert bound == max(competitors)


def test_finite_binary_values_across_subnormal_range():
    a = np.array([0.0, -0.0, np.nextafter(0.0, 1.0), np.finfo(float).max, -0.923])
    n, u = integers(a)
    assert all(Fraction(t, u) == Fraction(float(v)) for t, v in zip(n, a, strict=True))
    # The high-magnitude terms cancel, leaving the smallest representable value.
    x = np.array([[1e200, 1e200, np.nextafter(0.0, 1.0)]])
    k = np.array([1e100, -1e100, 1.0])
    assert support(x, (1,), k, k) == Fraction(1, 2**1074)


def test_infeasible_exact_and_feasible_equality():
    d = (-3, 4, -1)
    for scale in [0.125, 0.0625]:
        values = [0.0, 0.0, 0.0]
        info = margin(values, [0.0, 0.25, 0.0], [scale] * 3, d, Fraction(0))
        assert info["incompatible_within_one_scale"] == (scale < 0.125)
        assert info["min_peak_error_in_units"] == 1 / (8 * scale)
        assert Fraction(info["exact_gap_less_allowance"]) == 1 - 8 * Fraction(scale)


def test_targets_have_the_specified_scale():
    k = 0.12 * 0.5 / (4 * 0.04 * np.sin(np.pi / 4))
    for f, h in zip((0.0, 0.25), REQUESTS, strict=True):
        expected = (0.325 * (1.0 / (1.0 + 2j * np.pi * f * 0.35)) * k).real
        assert abs(expected - float.fromhex(h)) < 2e-16


@pytest.mark.parametrize("bad", [np.array([np.inf]), np.array([], float), np.zeros(3, np.float32)])
def test_invalid_scaling(bad):
    with pytest.raises(ValueError):
        integers(bad)


def test_invalid_bounds_and_hash(tmp_path):
    with pytest.raises(ValueError):
        support(np.eye(2), (1, -1), np.ones(2), np.zeros(2))
    with pytest.raises(ValueError):
        support(np.eye(2), (1,), np.ones(2), np.ones(2))
    with pytest.raises(ValueError):
        margin([1.0], [2.0], [0.1], [0], Fraction(0))
    f = tmp_path / "other.npy"
    f.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="hash"):
        inspect(f)
