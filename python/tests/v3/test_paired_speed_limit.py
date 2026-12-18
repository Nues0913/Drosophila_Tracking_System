"""Arithmetic and row checks for the paired-speed support argument."""

from fractions import Fraction as F

import numpy as np
import pytest

from scripts.v3 import paired_speed_limit as s


def ids():
    return np.arange(384, 408, 2, dtype=np.int64), np.arange(408, 432, 2, dtype=np.int64)


def test_exact_objective_and_repeated_rows():
    h, k = ids()
    keep = np.arange(385, 455, 2)
    M = np.arange(720, dtype=object)
    q = s.coefficient(h, k, np.zeros(0, dtype=object), keep)
    assert F(q @ M, 12 * s.S) == 24000
    d = s.scaled(np.arange(756, dtype=float) / 16)
    q = s.coefficient(h, k, d, keep)
    expect = (
        F(24000) - F(d[:720] @ M, s.S) - F(d[720] * sum(M[k]), 12 * s.S) - F(d[721:] @ M[keep], s.S)
    )
    assert F(q @ M, 12 * s.S) == expect


@pytest.mark.parametrize("bad", ["repeat", "negative", "small", "odd", "outside", "wrongtype"])
def test_wrong_pair(bad):
    h, k = ids()
    if bad == "repeat":
        h[0] = k[1]
    elif bad == "negative":
        k[0] = -1
    elif bad == "small":
        h = h[:8]
    elif bad == "odd":
        h[2] += 1
    elif bad == "outside":
        h[0] = 720
    elif bad == "wrongtype":
        k = k.astype(float)
    with pytest.raises(ValueError):
        s.check_rows(h, k)


def test_bad_duals():
    h, k = ids()
    with pytest.raises(ValueError):
        s.coefficient(h, k, np.ones(385, dtype=object), np.arange(35))
    with pytest.raises(ValueError):
        s.coefficient(h, k, np.ones(756, dtype=object), np.zeros(35, int))
    with pytest.raises(ValueError):
        s.box_upper(np.array([1], object), 1, np.array([1], object), np.array([4], object))


def test_support_box():
    rng = np.random.default_rng(2506)
    for _ in range(35):
        a = s.scaled(rng.uniform(-0.3, 0.0, 24))
        b = s.scaled(rng.uniform(0.1, 0.7, 24))
        x = s.scaled(rng.normal(size=24)) * s.S
        q = s.box_upper(x, 0, a, b)
        assert q == sum(
            max(F(c * m, 12 * s.S**3), F(c * n, 12 * s.S**3))
            for c, m, n in zip(x, a, b, strict=True)
        )
        assert s.box_upper(x, 1, a, b) > q


def test_signed_ball_center():
    y = s.scaled(np.array([0.25, 0.25])) * s.S
    d = s.scaled(np.array([0.25, 0.25]))
    a = np.array([0, 1])
    groups = [(a, F(1, 2), F(1, 4))]
    mu = s.scaled(np.array([0.25]))
    assert s.certify_cones(y, 0, d, mu, groups) == F(1, 8)
    with pytest.raises(ValueError):
        s.certify_cones(y, 1, d, mu, groups)
    with pytest.raises(ValueError):
        s.certify_cones(y, 0, d, mu, [(a, F(1, 5), None)])


def test_intervals_on_first_and_last_row():
    _, k = ids()
    y = np.zeros(720, dtype=object)
    y[k] = s.S**2 // 256
    d = s.scaled(np.ones(756))
    a = {720: (F(0), F(1, 256)), 721: (F(-1), F(2))}
    assert s.certify_segments(y, 0, d, a, [2], k) == F(2) + F(1, 256)
    with pytest.raises(ValueError):
        s.certify_segments(y, 1, d, a, [2], k)
    y[2] = -2 * s.S**2
    with pytest.raises(ValueError):
        s.certify_segments(y, 0, d, a, [2], k)


def test_empty_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        s.verify(tmp_path)
