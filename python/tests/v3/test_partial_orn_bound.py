"""The VA2 upper bound is exact for the supplied rational envelope."""

from fractions import Fraction as F

import numpy as np
import pytest

from scripts.v3.partial_orn_bound import bounds, checked, outward, product, validate, witness


def test_comparison_with_high_row_sum():
    edges = [(0, 1, F(2)), (1, 0, F(1, 5))]
    p, rho = witness(2, edges)
    assert max(product(2, edges, [F(1), F(1)])) > 1
    assert 0 < rho < 1
    rate, slope, margin = validate(2, edges, p, [F(-1), F(-1)], F(9, 10))
    assert 0 < rate < slope < 0.001
    assert margin > 0


@pytest.mark.parametrize("v", [F(1, 3), F(54, 100), F(119, 100), F(13, 10)])
def test_positive_series(v):
    rate, slope = bounds(v, 8)
    precise = bounds(v)
    assert rate > precise[0] and slope > precise[1]
    assert np.logaddexp(0.0, -10.0 * float(v)) * 0.1 < float(outward(precise[0]))
    assert 1 / (1 + np.exp(10 * float(v))) <= float(outward(precise[1]))


@pytest.mark.parametrize("x", [F(0), F(1), F(1, 3), F(10, 9), F(1, 10**30)])
def test_outward_rounding(x):
    assert x <= F(outward(x)) < x + F(1, 10**12)


def test_no_certificate_for_large_feedback():
    with pytest.raises(ArithmeticError):
        witness(1, [(0, 0, F(1))])
    with pytest.raises(ValueError):
        validate(1, [(0, 0, F(1))], [F(1)], [F(-1)], F(1, 2))
    with pytest.raises(ValueError):
        validate(1, [], [F(1)], [F(0)], F(1, 2))
    with pytest.raises(ValueError):
        product(2, [(1, 1, F(-1))], [F(1), F(2)])
    with pytest.raises(ValueError):
        product(2, [(1, 2, F(1))], [F(1), F(2)])
    with pytest.raises(ValueError):
        bounds(F(-1, 13))


def test_reject_other_source(tmp_path):
    p = tmp_path / "x.npz"
    p.write_bytes(b"x")
    with pytest.raises(ValueError, match="checksum"):
        checked(p, "0" * 64)
