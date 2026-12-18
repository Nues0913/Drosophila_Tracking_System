"""Numerical checks for the offline odor-dependent wind analysis."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.v3.odor_wind_modulation import difference, prepare


def instance(n):
    rng = np.random.default_rng(70001 + n)
    w = rng.uniform(-0.83 / n, 0.83 / n, (n, n))
    tau = 10 ** rng.uniform(-1.6, 0.95, n)
    src, reader, left, right = rng.standard_normal((4, n))
    return csr_matrix(w), tau, reader, src, 0.18 * left, 0.18 * right


def dense(weights, tau, src, reader, hz, before, after):
    """Separate one slope change at a time by its rank-one matrix contribution."""
    step = -np.expm1(-0.01 / tau)
    A = step[:, None] * weights.toarray()
    identity = np.eye(len(src))
    z = np.exp(0.1j * np.pi * hz)
    old = np.diag(1.0 - step) + A * before
    new = np.diag(1.0 - step) + A * after
    x = np.linalg.solve(
        z * identity - np.linalg.matrix_power(old, 5),
        sum(np.linalg.matrix_power(old, j) @ (step * src) for j in range(5)),
    )
    start = x.copy()
    effect = np.zeros_like(A, dtype=complex)
    for _ in range(5):
        effect = new @ effect + A * (x * (after - before))
        x = old @ x + step * src
    np.testing.assert_allclose(x, z * start, atol=1e-11, rtol=1e-10)
    body = z * np.linalg.solve(z * identity - np.linalg.matrix_power(new, 5), effect)
    return (reader * after) @ body + (reader * (after - before)) * x


@pytest.mark.parametrize("n", [1, 3, 8])
@pytest.mark.parametrize("hz", [0.0, 0.001, 0.25, 2.0, 9.97])
def test_separate_all_neurons(n, hz):
    w, tau, r, p, left, right = instance(n)
    a = prepare(w, tau, left, r, 0.05, p, hz)
    b = prepare(w, tau, right, r, 0.05, p, hz)
    d = difference(a, b)
    rev = difference(b, a)
    scale = 0.5 * (a.multiplier + b.multiplier)
    one = dense(w, tau, p, r, hz, a.slope, b.slope)
    two = -dense(w, tau, p, r, hz, b.slope, a.slope)
    np.testing.assert_allclose(d.contributions, scale * (one + two) * 0.5, atol=1.0e-10)
    np.testing.assert_allclose(d.order_difference, scale * (one - two) * 0.5, atol=1.0e-10)
    np.testing.assert_allclose(d.contributions, -rev.contributions, atol=1.0e-11)
    np.testing.assert_allclose(d.contributions.sum() + d.saturation, d.target, atol=1.0e-10)
    assert d.residual < 1.0e-10
    assert np.all(difference(a, a).contributions == 0)


def test_single_slope_and_saturation():
    w = csr_matrix((3, 3))
    t = np.array([0.8, 0.2, 0.5])
    x = np.array([-0.03, 0.02, -0.044])
    y = x.copy()
    y[1] = 0.33
    args = (np.ones(3), 0.7, np.array([1.0, -1.0, 0.0]), 0.25)
    a = prepare(w, t, x, *args)
    b = prepare(w, t, y, *args)
    d = difference(a, b)
    assert abs(d.saturation) > 0.001
    assert np.flatnonzero(d.contributions).tolist() == [1]
    assert not np.any(d.order_difference)


def test_inconsistent_and_different_shapes():
    w, t, r, p, x, y = instance(4)
    a = prepare(w, t, x, r, 0.01, p, 0.25)
    b = prepare(w, t, y, r, 0.01, p, 0.25)
    with pytest.raises(ArithmeticError):
        difference(a, replace(b, latent=b.latent + 0.3))
    with pytest.raises(ValueError):
        difference(a, replace(b, membrane=b.membrane[:, :1]))
    with pytest.raises(ValueError):
        prepare(w, t, x, r[:-1], 0.01, p, 0.25)
    with pytest.raises(ValueError):
        prepare(w, t, x, r, float("nan"), p, 0.25)
    with pytest.raises(ValueError):
        prepare(w, -t, x, r, 0.01, p, 0.25)
