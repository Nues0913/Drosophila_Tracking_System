"""Direct, small-matrix checks for period-end sampling and signed feedback."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.v3.check_wind_response import angular, boundary, digest, run, voltage


@pytest.mark.parametrize("n", [1, 6, 17])
@pytest.mark.parametrize("f", [0.0, 0.1, 0.25, 1.0, 2.0, 9.99])
def test_lifted_frequency(n, f):
    rng = np.random.default_rng(91233 + n)
    W = rng.uniform(-0.65, 0.65, (n, n)) / n
    e = csr_matrix(W)
    p = rng.uniform(-0.4, 0.45, n)
    tau = 10 ** rng.uniform(-1.8, 1, n)
    d = rng.uniform(0.15, 0.95, n)
    q, err = boundary(e, tau, d, p, f)
    a = 1 - np.exp(-0.01 / tau)
    k = np.diag(1 - a) + a[:, None] * W * d[None, :]
    phase = np.exp(2j * np.pi * f * 0.05)
    drive = sum(np.linalg.matrix_power(k, i) for i in range(5)) @ (a * p)
    ref = phase * np.linalg.solve(phase * np.eye(n) - np.linalg.matrix_power(k, 5), drive)
    assert err < 1.0e-10 and np.isfinite(q).all()
    np.testing.assert_allclose(q, ref, rtol=1.0e-8, atol=1.0e-10)
    if f == 0:
        np.testing.assert_allclose(
            q, np.linalg.solve(np.eye(n) - W * d[None, :], p), rtol=1.0e-9, atol=1.0e-9
        )


def test_linear_readout_chain():
    W = csr_matrix([[-0.3, 0.4], [0.02, -0.1]])
    c = np.array([0.21, -0.05])
    T = np.array([0.15, 1.2])
    r = np.array([0.3, -1.5])
    projection = np.arange(12, dtype=float).reshape(2, 6) * 0.1
    result, err = angular(W, T, c, projection, r, -0.13, 0.3, 0.0)

    def evaluate(x):
        v, _ = voltage(W, x)
        return 1.5 * np.tanh(0.1 * np.logaddexp(0.0, 10 * v) @ r - 0.13)

    for i, sig in enumerate(
        [[0.25, 0.25, -0.25, -0.25, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.5, -0.5]]
    ):
        t = projection @ sig
        assert result[i].real == pytest.approx(
            (evaluate(c + t * 0.00001) - evaluate(c - t * 0.00001)) / 0.00002, abs=1.0e-8
        )
    assert err < 1.0e-10 and np.max(abs(result.imag)) < 1.0e-10


@pytest.mark.parametrize("frequency", [-1.0, 10.0, float("nan"), float("inf")])
def test_reject_frequencies(frequency):
    with pytest.raises(ValueError):
        boundary(csr_matrix((1, 1)), np.ones(1), np.ones(1), np.ones(1), frequency)


def test_reject_bad_system():
    w = csr_matrix([[0.1]])
    with pytest.raises(ArithmeticError):
        voltage(csr_matrix([[1.001]]), np.array([1.0]))
    with pytest.raises(ValueError):
        voltage(w, np.array([np.inf]))
    with pytest.raises(ValueError):
        voltage(w, np.ones(2))
    for value in [0.0, -0.01, np.inf]:
        with pytest.raises(ValueError):
            boundary(w, np.array([value]), np.ones(1), np.zeros(1), 0.25)
    with pytest.raises(ValueError):
        angular(w, np.ones(1), np.zeros(1), np.zeros((1, 6)), np.ones(1), 0.0, 0.0, 0.25)
    for value in [1.1, -0.01, np.nan]:
        with pytest.raises(ValueError):
            boundary(w, np.ones(1), np.array([value]), np.ones(1), 1.0)


def test_zero_and_complex_inputs():
    w = csr_matrix([[0.0]])
    t = np.ones(1)
    d = np.array([0.5])
    a, e = boundary(w, t, d, np.array([0.0]), 0.25)
    assert e == 0.0 and a[0] == 0.0
    b, _ = boundary(w, t, d, np.array([1.0j]), 0.25)
    c, _ = boundary(w, t, d, np.array([1.0]), 0.25)
    assert abs(b - 1.0j * c).max() < 1.0e-13


def test_bound_to_input(tmp_path):
    a = tmp_path / "study.npz"
    np.savez_compressed(a, names=np.array(["conflict", "conflict"]))
    with pytest.raises(ValueError, match="hash"):
        run(a, "f" * 64)
    with pytest.raises(ValueError, match="roster"):
        run(a, digest(a))
