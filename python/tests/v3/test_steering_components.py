"""Counterfactual readout integrity and completeness on the source graph."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from scripts.v3.steering_components import attribute, readout_pairs, replay, tanh_slope

ROOT = Path(__file__).resolve().parents[3]


def test_pairs():
    assert readout_pairs(ROOT) == ((3, 4), (9, 2), (8, 6), (1, 0), (5, 7))


@pytest.mark.parametrize("x", [-900.0, -15.0, -2.0, -0.2, 0.0, 0.3, 1.0, 10.0, 900.0])
def test_slope(x):
    y = np.array([-901.0, -1.1, 0.0, 0.4, 6.0, 802.0, x, x + 1.0e-14])
    a = np.full_like(y, x)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        k = tanh_slope(a, y)
        assert (k >= 0.0).all() and (k <= 1.0 + 1.0e-14).all()
        np.testing.assert_allclose(k * (a - y), np.tanh(a) - np.tanh(y), atol=1.0e-13, rtol=1.0e-13)
        np.testing.assert_allclose(k, tanh_slope(y, a), atol=1.0e-14)
        assert k[6] == pytest.approx(1.0 - np.tanh(x) ** 2, abs=1.0e-14)
        assert k[7] == pytest.approx(k[6], abs=1.0e-12)
    assert np.ndim(tanh_slope(x, x)) == 0


def outputs(x, bias):
    return 1.5 * np.tanh(x.sum(-1) + bias)


@pytest.mark.parametrize("scale", [1.0e-6, 0.1, 1.0, 20.0, 100.0])
def test_reconstruction_and_relabeling(scale):
    rng = np.random.default_rng(117)
    raw = rng.normal(size=(4, 19, 7, 5)) * scale
    y = outputs(raw, 0.2)
    parts = attribute(raw, 0.2, y.astype("f4"))
    np.testing.assert_allclose(parts.wind.sum(-1), (y[0] + y[1] - y[2] - y[3]) / 4.0, atol=1.0e-12)
    np.testing.assert_allclose(parts.odor.sum(-1), (y[0] - y[1] + y[2] - y[3]) / 4.0, atol=1.0e-12)
    mirror = [1, 0, 3, 2]
    f = attribute(raw[mirror], 0.2, y[mirror])
    for key, k in zip(("common", "odor", "wind", "interaction"), [1, -1, 1, -1], strict=True):
        np.testing.assert_allclose(getattr(f, key), k * getattr(parts, key), atol=1.0e-12)
    other = [0, 2, 1, 3]
    g = attribute(raw[other], 0.2, y[other])
    np.testing.assert_allclose(g.odor, parts.wind, atol=1.0e-12)
    np.testing.assert_allclose(g.wind, parts.odor, atol=1.0e-12)


def test_opposing_pair_effects_do_not_disappear():
    x = np.zeros((4, 5))
    x[0, 0] = x[2, 0] = 0.6
    x[0, 2] = x[2, 2] = -0.6
    z = attribute(x, 0.0, np.zeros(4))
    assert z.odor[0] == pytest.approx(0.45)
    assert z.odor[2] == pytest.approx(-0.45)
    assert np.array_equal(z.wind, np.zeros(5))


def test_independent_quadrature():
    rng = np.random.default_rng(124)
    x = rng.uniform(-1.0, 1.0, (4, 23, 5))
    val = attribute(x, 0.12, outputs(x, 0.12))
    nodes, weights = np.polynomial.legendre.leggauss(80)
    for name, edges in [("odor", [(0, 1), (2, 3)]), ("wind", [(0, 2), (1, 3)])]:
        direct = np.zeros_like(x[0])
        for i, j in edges:
            for t, m in zip((1.0 + nodes) * 0.5, weights * 0.5, strict=True):
                a = t * x[i] + (1.0 - t) * x[j]
                rate = 1.0 - np.tanh(0.12 + a.sum(-1)) ** 2
                direct += 0.25 * m * 1.5 * rate[:, None] * (x[i] - x[j])
        np.testing.assert_allclose(direct, getattr(val, name), atol=1.0e-13, rtol=1.0e-12)


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "extra",
        "width",
        "span",
        "scalar",
        "y",
        "x",
        "finite",
        "output",
        "bias",
        "scale",
        "shape",
    ],
)
def test_rejected(problem):
    a = np.ones((4, 2, 5))
    y = outputs(a, 0.1)
    b = 0.1
    if problem == "missing":
        a = a[:3]
    if problem == "extra":
        a = np.zeros((5, 2, 5))
    if problem == "width":
        a = a[:, :, :4]
    if problem == "span":
        a = a[:, :0]
    if problem == "scalar":
        a = 1.0
    if problem == "y":
        y = y[:, 0]
    if problem == "x":
        a[0, 0, 1] = np.nan
    if problem == "finite":
        y[2, 1] = np.inf
    if problem == "output":
        y[1, 1] += 0.1
    if problem == "bias":
        b = np.array([0.1])
    if problem == "scale":
        a[0, 0, 1] = 1.0e8
    with pytest.raises(ValueError):
        if problem == "shape":
            tanh_slope([0.0, 0.0], [0.0])
        else:
            attribute(a, b, y)


def test_bad_report(tmp_path):
    path = tmp_path / "fake.npz"
    np.savez(path, y=np.zeros(2), dn=np.zeros(2))
    with pytest.raises(ValueError, match="changed source"):
        replay(path, "0" * 64, ROOT)
    with pytest.raises(ValueError, match="measurement keys"):
        replay(path, hashlib.sha256(path.read_bytes()).hexdigest(), ROOT)
    np.savez(path, y=np.zeros(2), dn=np.zeros(2), B=[1.0], rmu=[0.0], scale=[0.0], bias=[0.0])
    with pytest.raises(ValueError, match="modified"):
        replay(path, hashlib.sha256(path.read_bytes()).hexdigest(), ROOT)
