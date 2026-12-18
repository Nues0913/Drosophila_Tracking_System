"""Small witnesses with closed form answers for the steering limit verifier."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from scripts.v3 import steering_limit as r


def scalar():
    d = dict(
        A=np.array([[1.0], [-1.0]]),
        b=np.array([0.5, 1.0]),
        V=np.eye(1),
        lo=np.array([-2.0]),
        hi=np.array([2.0]),
        U=np.ones((1, 1)) * 2.0,
        groups=np.array([0, 1], np.int64),
        F=np.array([[1.0], [-1.0]]),
        baseline=np.array([-0.25, -0.25]),
        odor=np.array([True, False]),
        ids=np.array([1, 4], np.int64),
    )
    return d, dict(test=np.eye(1), ids=np.array([0], np.int64))


def vec(*v):
    return r.scaled(np.array(v, dtype=float))


@pytest.mark.parametrize("x", [0.5, -0.1, 1.0e-15, 3.2, 0.0, -0.0, 2.0**-192])
def test_lift(x):
    v = vec(x)[0]
    assert type(v) is int and Fraction(v, r.S) == Fraction(x)


@pytest.mark.parametrize("x", [np.nan, np.inf, -np.inf, 2.0**-193, 1.0e22])
def test_lift_refuses_invalid(x):
    with pytest.raises(ValueError):
        vec(x)


def test_rational_radius():
    d, q = scalar()
    q["test"][0, 0] = 0.75
    a = r.LinearResponse.build(d, q)
    assert a.bound == 2
    q["test"][0, 0] = -0.25
    with pytest.raises(ValueError):
        r.LinearResponse.build(d, q)


def test_unrounded_box_and_residual():
    a = r.LinearResponse.build(*scalar())
    for box in [0.0, 0.125, 0.25, 1.0]:
        # Split the same unit direction among box and residual, without
        # charging any linear or cone multipliers. Both bounds must agree.
        assert a.upper(vec(1, 0), vec(0, 0), vec(box), vec(0)) == Fraction(7, 4)


def test_active_linear():
    a = r.LinearResponse.build(*scalar())
    assert a.upper(vec(2, 0), vec(2, 0), vec(0), vec(0)) == Fraction(1, 4)
    assert a.feasible(vec(0.5)) == [Fraction(1, 4), Fraction(-3, 4)]
    with pytest.raises(ValueError):
        a.feasible(vec(np.nextafter(0.5, np.inf)))


def test_cone_and_opposite_sides():
    a = r.LinearResponse.build(*scalar())
    assert a.upper(vec(0, 1), vec(0, 0), vec(0), vec(-0.5)) == Fraction(1, 4)
    assert a.upper(vec(1, 1), vec(0, 0), vec(0), vec(0)) == Fraction(-1, 4)
    assert r.ceilnorm([3, 4]) == 5
    assert r.ceilnorm([2, 3]) == 4
    assert r.ceilnorm([2**256, 1]) == 2**256 + 1
    with pytest.raises(ValueError):
        a.feasible(vec(-0.50000000001))


def test_two_dimensional_nondiagonal():
    d, q = scalar()
    d.update(
        V=np.array([[1.0, 0.5], [0.0, 1.0], [0.5, 1.0]]),
        lo=np.array([-1.0, -0.5, -1.0]),
        hi=np.array([1.0, 0.25, 0.5]),
        F=np.array([[2.0, 1.0], [1.0, 1.0]]),
        A=np.eye(2),
        U=np.eye(2),
        groups=np.array([0, 2], np.int64),
    )
    q.update(test=np.array([[1.0, -0.5], [0.0, 1.0]]), ids=np.array([0, 1], np.int64))
    a = r.LinearResponse.build(d, q)
    assert a.bound == Fraction(5, 4)
    # Random valid dual combinations bound every feasible point on a grid.
    pr = np.random.default_rng(1702)
    grid = []
    for w in itertools.product(np.arange(-8, 9) / 8, repeat=2):
        try:
            grid.append(a.feasible(vec(*w)))
        except ValueError:
            pass
    assert len(grid) > 35
    for _ in range(33):
        c = pr.integers(1, 6, 2)
        u = a.upper(vec(*c), vec(*pr.random(2)), vec(*pr.normal(size=3)), vec(*pr.normal(size=2)))
        assert max((int(c[0]) * x + int(c[1]) * y) / int(c.sum()) for x, y in grid) <= u


@pytest.mark.parametrize("c,a", [([0, 0], [0, 0]), ([1, -1], [0, 0]), ([1, 1], [-1.0e-12, 0])])
def test_dual_nonnegative(c, a):
    s = r.LinearResponse.build(*scalar())
    with pytest.raises(ValueError):
        s.upper(vec(*c), vec(*a), vec(0), vec(0))


@pytest.mark.parametrize("key", ["groups", "lo", "b", "baseline", "ids"])
def test_bad_inputs(key):
    d, q = scalar()
    d[key][0] = {"groups": -1, "lo": 0.1, "b": -0.25, "baseline": 1.0, "ids": 7}[key]
    with pytest.raises(ValueError):
        r.LinearResponse.build(d, q)


def test_exact_signs_and_margins():
    p = [True] * 6 + [False] * 4
    points = [Fraction(6 if v else 3, 100) for v in p]
    assert r.admit(points, p, True)["ten"]
    points[0] -= Fraction(1, 10**38)
    assert not r.admit(points, p, True)["ten"]
    assert r.admit(points, p, False)["ten"]
    points[0] = Fraction(0)
    assert not r.admit(points, p, False)["ten"]


def test_disjoint_cuts_and_missing_evidence():
    p = [True] * 7 + [False] * 4
    check = r.classify(list(range(11)), p, [[0, 1], [3, 6]], False)
    assert (
        check["combinations"] == 11 and check["covered"] == 11 and check["decision"] == "impossible"
    )
    r1 = r.classify(list(range(11)), p, [[0, 1]], False)
    assert r1["covered"] == 9 and r1["decision"] == "undecided"
    assert r.classify(list(range(11)), p, [[0, 1]], True)["decision"] == "feasible"
    with pytest.raises(ValueError):
        r.classify(list(range(11)), p, [[0, 1], [3, 6]], True)


def test_groups_not_replaceable():
    p = [True] * 9 + [False]
    assert r.classify(list(range(10)), p, [], False)["decision"] == "impossible"
    p = [True] * 5 + [False] * 6
    assert r.classify(list(range(11)), p, [], False)["combinations"] == 0
    p = [True] * 14 + [False] * 6
    assert r.classify(list(range(20)), p, [], False)["combinations"] == sum(
        math.comb(14, i) * math.comb(6, 10 - i) for i in (6, 7, 8)
    )


def test_digest_before_load(tmp_path):
    p = tmp_path / "wrong.npz"
    p.write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="differs"):
        r.load(p, "00" * 32)
