"""Test interval arithmetic with exact dyadics and tiny subnormals."""

from fractions import Fraction as F

import numpy as np
import pytest

from scripts.v3 import steering_coordinates as c


def sample(amp=0.5):
    # Three response rows. One target and two protected controls.
    d = dict(
        M=np.array([[0.125], [0.25], [0.125]]),
        target=np.array([0]),
        base=np.array([-0.0625]),
        side=np.array([1.0]),
        windows=np.array([5]),
        odor=np.array([True]),
        aux=np.array([], dtype=np.int64),
        extraL=np.zeros(3),
        extraH=np.zeros(3),
        offset=np.array([0, 2]),
        radius=np.array([0.5]),
        mean=np.array([0.25]),
        nrow=np.array([1, 2]),
    )
    w = dict(lo=c.scaled(np.array([-amp])), hi=c.scaled(np.array([amp])))
    return d, w


def assess(d, w, point, normal):
    p = c.scaled(np.array([[point]], dtype=np.float64))
    z = c.scaled(np.array([[normal, 0.0, 0.0]]))
    mu = c.scaled(np.zeros((1, 1)))
    y, v, pe, ze = c.interval_product(d["M"], p, z)
    return c.compare(d, w, (5,), p[0], z[0], mu[0], y[0], v[0], pe[0], ze[0])


def test_scalar_separation_and_surplus():
    d, w = sample(0.5)
    bad = assess(d, w, 0.25, 1.0)
    assert bad["result"] == "separation"
    assert 0.05999 < bad["gap"] <= 0.06
    d, w = sample(2.0)
    assert assess(d, w, 1.0, 1.0)["result"] == "point"
    assert assess(d, w, 0.999, 0.0)["inside"]
    assert assess(d, w, 0.0, 1.0)["result"] == "undetermined"
    assert not assess(d, w, 2.0, 0.0)["inside"]


def test_reversed_axis():
    d, w = sample(1.5)
    d["side"] *= -1.0
    assert assess(d, w, -1.0, 1.0)["inside"]
    assert not assess(d, w, 1.0, -1.0)["inside"]
    d, w = sample(0.01)
    d["side"] *= -1.0
    assert assess(d, w, 0.0, -1.0)["result"] == "separation"


def test_near_boundary_is_conservative():
    d, w = sample(0.5)
    # Threshold protection through a held-positive response.
    d["odor"][0] = False
    d["base"][0] = -0.0325
    assert assess(d, w, 0.5, 1.0)["result"] != "point"


@pytest.mark.parametrize("n,rows", [(1, 1), (7, 6), (12, 33), (3, 64)])
def test_all_exact_products_in_bounds(n, rows):
    r = np.random.default_rng(rows)
    a = r.normal(size=(rows, n))
    a[::2, :2] *= 2.0**-239
    a[0, 0] = np.nextafter(0.0, 1.0)
    p = c.scaled(r.normal(size=(2, n)))
    z = c.scaled(r.normal(size=(2, rows)))
    y, v, pe, ze = c.interval_product(a, p, z)
    for b in range(len(p)):
        for i in range(rows):
            exact = sum(F(q) * u * c.S for q, u in zip(a[i], p[b], strict=True))
            assert abs(exact - y[b, i]) <= pe[b]
        for j in range(n):
            exact = sum(F(q) * u * c.S for q, u in zip(a[:, j], z[b], strict=True))
            assert abs(exact - v[b, j]) <= ze[b]


def test_mean_cost_closed_form():
    z = c.scaled(np.array([3.0, 4.0]))
    assert c.cone_score(z, 0, F(1), None) >= F(7071, 1000)
    assert c.cone_score(z, 3 * c.S, F(1), F(0)) >= 1
    assert c.cone_score(z, 3 * c.S, F(1), F(0)) < F(3, 2)
    with pytest.raises(ValueError):
        c.cone_score(z, 1, F(1), None)


def test_large_roots():
    for j in (1, 3, 27, 312):
        p = 2**j
        assert c.ceiling(p * p) == p
        assert c.ceiling(p * p + 1) == p + 1
        assert c.ceiling(p * p - 1) == p
    with pytest.raises(ValueError):
        c.ceiling(-1)


@pytest.mark.parametrize(
    "failure",
    ["repeated", "lost", "unknown", "sign", "group", "target", "cone", "source", "dim", "finite"],
)
def test_fail_closed(failure):
    d, w = sample(1.25)
    with pytest.raises(ValueError):
        if failure == "repeated":
            c.ranges(d, (5, 5))
        elif failure == "lost":
            c.ranges(d, (1,))
        elif failure == "unknown":
            c.ranges(d, (5, 6))
        elif failure == "sign":
            d["side"][0] = 0.0
        elif failure == "group":
            d["nrow"][0] = 2
        elif failure == "target":
            d["base"][0] = 0.2
        elif failure == "cone":
            d["radius"][0] = -1.0
        elif failure == "source":
            d["offset"][-1] = 1
        elif failure == "dim":
            d["M"] = d["M"][:2]
        elif failure == "finite":
            d["M"][0] = np.nan
        assess(d, w, 1.0, 1.0)


def test_composition_groups():
    w = np.arange(36)
    on = w < 25
    b = -np.ones(36)
    target = list(range(8)) + [29, 32]
    assert c.composition(w, on, b, target) == {"plume": 8, "loss": 2}
    for ids in [list(range(10)), list(range(22, 32)), [1] * 10, list(range(9)), target[:-1] + [45]]:
        with pytest.raises(ValueError):
            c.composition(w, on, b, ids)
    b[29] = 0.001
    with pytest.raises(ValueError):
        c.composition(w, on, b, target)


def test_truncated_transpose_magnitude():
    # Terms below a single output unit are still charged by the 1-norm.
    x = np.full((5, 3), np.ldexp(1.0, -250))
    p = c.scaled(np.array([[1.0, -1.0, 0.5]]))
    z = c.scaled(np.array([[0.5, 2.0, 0.0, 12.0, -7.0]]))
    y, v, pe, ve = c.interval_product(x, p, z)
    assert not y.any() and not v.any()
    assert pe[0] == c.S * 5 // 2 and ve[0] == c.S * 43 // 2


def test_unsupported_check(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        c.verify(tmp_path, "open")
