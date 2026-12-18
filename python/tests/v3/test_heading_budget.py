"""Analytical and independent geometric checks with synthetic motion."""

import math

import numpy as np
import pytest

from scripts.v3.heading_budget import DT, GRID, PERMITTED, compute, excluded, lower_cap, sector


@pytest.mark.parametrize("theta", [0.0, math.pi * 0.25, math.pi * 0.56, math.pi, 1.5 * math.pi])
def test_sector_by_sampling(theta):
    rng = np.random.default_rng(102756)
    a = np.linspace(-min(theta, math.pi), min(theta, math.pi), 50003)
    for _ in range(11):
        d = rng.uniform(0.1, 5.0)
        b = rng.uniform(-2 * math.pi, 2 * math.pi)
        p = d * np.exp(1j * b)
        h = np.exp(1j * a)
        q = np.minimum(np.maximum(np.real(p * np.conj(h)), 0.0), 2.0) * h
        val = sector(d, b, theta)
        ref = min(np.abs(p - q))
        assert val <= ref + 1.0e-12 and ref - val < 0.0003


@pytest.mark.parametrize("z", [0.01, 0.10, 0.25, 0.60, 1.0, 1.4])
def test_angle_bisection(z):
    x = np.ones((1, 1199))
    a = np.pi / 4 + z
    bound, none = lower_cap(x, x * a, x * 0.0, x * 0.0)
    expected = np.rad2deg(z - np.arcsin(0.00020))
    assert bound[0] <= expected <= bound[0] + 0.000002
    assert not none[0]


@pytest.mark.parametrize("k", [0, 239, 240, 241, 1199])
def test_241_rule(k):
    d = np.ones((2, 1199))
    d[0, :k] = 2.1
    angle = d * 0.0
    angle[1, :k] = math.pi
    a = excluded(d, angle, d * 0.0, d * 0.0, 0.0)
    assert a.tolist() == [[k, k], [0, k]]
    size, none = lower_cap(d, angle, d * 0.0, d * 0.0)
    assert bool(none[0]) == (k > PERMITTED)
    assert not none[1]
    assert bool(size[1] > 0.0) == (k > PERMITTED)


def paths():
    rng = np.random.default_rng(12769)
    y = rng.uniform([0.0, -1.5], [0.48, 1.5], size=(2, 6, 1200, 2))
    q = np.cumsum(y[..., 1], axis=2) * DT
    radius = np.sinc(y[..., 1] * DT / (2.0 * np.pi))
    z = DT * np.cumsum(radius * y[..., 0] * np.exp(1j * (q - 0.5 * DT * y[..., 1])), axis=2)
    ta = 2.4 + 0.5j + 0.3 * np.sin(0.01 * np.arange(1200))
    x = ta[None, None, :] - np.roll(z, 1, axis=2)
    x[:, :, 0] = ta[0]
    heading = np.roll(q, 1, axis=2)
    heading[:, :, 0] = 0.0
    return np.concatenate(
        [abs(x)[..., None], np.angle(x * np.exp(-1j * heading))[..., None], y], axis=-1
    )


def test_opposite_not_excluded():
    a, b = paths()
    for base, other in [(a, b), (b, a)]:
        q = compute(base, other)
        r = other[:, 1:, 0] > 2.0
        bad = r | (abs(other[:, 1:, 1]) > math.pi / 4)
        assert np.all(q["opposite"] <= np.column_stack([r.sum(1), bad.sum(1)]))
        assert len(GRID) == q["grid"].shape[1]


def test_same_course_distance():
    x = paths()[0]
    q = compute(x, x)
    assert np.array_equal(q["zero"], q["grid"][:, 0])
    assert not q["envelope"].any()
    assert not q["effective"].any()


@pytest.mark.parametrize("k,z", [(0, 0.0), (0, np.nan), (1, 8.0), (2, -0.1), (2, 1.0), (3, -1.8)])
def test_invalid(k, z):
    a, b = paths()
    a[0, 3, k] = z
    with pytest.raises(ValueError):
        compute(a, b)


def test_wrong_length():
    x = paths()[0]
    with pytest.raises(ValueError):
        compute(x[:, :1199], x)


@pytest.mark.parametrize("angle", [-0.01, 3.2, np.inf])
def test_invalid_angle(angle):
    a = np.ones((1, 3))
    with pytest.raises(ValueError):
        excluded(a, a, a, a, angle)
