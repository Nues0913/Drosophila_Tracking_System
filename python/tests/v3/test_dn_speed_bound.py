"""Independent tests for signed equilibrium speed intervals."""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from scripts.v3.dn_speed_bound import (
    UNIT,
    activation,
    ceildiv,
    lower,
    negative_exp,
    product,
    run,
    sha256,
    upper,
    verify,
)


def test_directed_dyad_rounding_including_subnormals():
    for x in (
        0.0,
        -0.2,
        -1.0,
        np.nextafter(0.0, 1),
        np.nextafter(0.0, -1),
        2.0**-92,
        2.0**-93,
        -(2.0**-93),
        2.0**222,
    ):
        exact = Fraction(float(x))
        assert Fraction(lower(x), UNIT) <= exact <= Fraction(upper(x), UNIT)
        assert 0 <= upper(x) - lower(x) <= 1
    assert ceildiv(-1, 2) == 0
    with pytest.raises(ValueError):
        ceildiv(0, 0)
    with pytest.raises(ValueError):
        negative_exp(-1)


def test_independent_high_precision_elementary_check():
    rng = np.random.default_rng(2234109)
    with localcontext() as ctx:
        ctx.prec = 120
        n = Decimal(UNIT)
        for p in (
            0,
            1,
            2,
            UNIT // 2,
            UNIT,
            UNIT - 1,
            UNIT + 1,
            2 * UNIT,
            92 * UNIT - 1,
            92 * UNIT,
            93 * UNIT,
            *(int(t * UNIT) for t in rng.uniform(0, 110, 150)),
        ):
            lo, hi = negative_exp(p)
            assert 0 <= lo <= (-Decimal(p) / n).exp() * n <= hi <= UNIT
        cases = [-UNIT // 2, -1, 0, 1, UNIT // 2, 10 * UNIT, -10 * UNIT]
        for point in cases + [int(t * UNIT) for t in rng.uniform(-12, 12, 250)]:
            x = Decimal(point) / n
            val = (1 + (10 * x).exp()).ln() * n / 10
            slope = n / (1 + (-10 * x).exp())
            lo, hi, a, b = activation(point)
            assert 0 <= lo <= val <= hi and 0 <= a <= slope <= b <= UNIT
            assert hi - lo < 2000 and b - a < 2000


def toy():
    # A single recurrent cell. Evaluate two different currents at fixed weights.
    a = dict(
        current=np.array([[0.025], [0.0]]),
        cells=np.array([0]),
        scale=np.ones(1),
        B=np.array([[1.0, 0.0]]),
        pre=np.array([0]),
        post=np.array([0]),
        low=np.array([-0.33]),
        high=np.array([0.40]),
        old=np.array([0.20]),
        request=np.array([[0.3, 0.2], [0.2, 0.0]]),
    )
    p = dict(
        ids=np.array([0, 1]),
        voltage_lower=np.array([-0.45]),
        voltage_upper=np.array([0.45]),
        positive=np.ones(1),
        dual_lower=np.array([0.0]),
        dual_upper=np.array([2.0]),
    )
    return a, p


def test_all_signs_and_valid_boxes():
    assert product(-1, 2, -3, 5) == (-6, 10)
    a, p = toy()
    proof = verify(a, p)
    assert proof["separated"]
    hi = Fraction(proof["speed_upper"])
    assert hi == Fraction(0.025) / 4
    for w in np.linspace(-0.33, 0.4, 75):
        u = a["current"]
        x = u
        for _ in range(80):
            y = np.logaddexp(0.0, 10.0 * x) / 10.0
            x = u + w * y
        v = 0.5 / (1.0 + np.exp(-y[:, 0]))
        assert v[0] - v[1] <= float(hi)
        assert max(abs(v - a["request"][:, 0])) >= float(Fraction(proof["minimum_worst_error"]))
    a["request"][0, 0] = 0.200001
    t = verify(a, p)
    assert not t["separated"] and t["minimum_worst_error"] == "0"


def test_feedback_orientation_with_two_cells_and_opposite_signs():
    # Changing current enters cell 0 only. Cell 1 has negative readout.
    a, p = toy()
    a.update(
        current=np.array([[0.02, 0.0], [0.0, 0.0]]),
        pre=np.array([0, 1]),
        post=np.array([1, 0]),
        low=np.array([0.25, -0.25]),
        high=np.array([0.25, -0.25]),
        old=np.array([0.25, -0.25]),
        cells=np.array([1]),
        B=np.array([[-1.0, 0.0]]),
    )
    p.update(
        positive=np.ones(2),
        voltage_lower=-np.ones(2),
        voltage_upper=np.ones(2),
        dual_lower=np.array([-0.3, -1.1]),
        dual_upper=np.array([0.0, 0.0]),
    )
    proof = verify(a, p)
    assert Fraction(proof["latent_lower"]) < 0 and proof["speed_upper"] == "0"
    a["post"], a["pre"] = a["pre"], a["post"]
    with pytest.raises(ValueError, match="invariant"):
        verify(a, p)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("positive", [0.0]),
        ("dual_lower", [0.5]),
        ("dual_upper", [0.6]),
        ("voltage_lower", [0.0]),
        ("voltage_upper", [0.015]),
        ("ids", [1, 0]),
        ("ids", [1, 1]),
        ("ids", [-1, 2]),
        ("ids", [1.0, 0.0]),
        ("cells", [1]),
        ("scale", [0.0]),
        ("pre", [-1]),
        ("post", [1]),
        ("low", [0.5]),
        ("low", [float("nan")]),
        ("high", [1.0]),
        ("request", [[0.5, 0.0], [0.1, 0.0]]),
        ("current", [[1.0]]),
        ("B", [[float("inf"), 0.0]]),
    ],
)
def test_bad_certificates_rejected(key, bad):
    a, p = toy()
    (a if key in a else p)[key] = np.array(bad)
    with pytest.raises(ValueError):
        verify(a, p)


def test_digests(tmp_path):
    a, p = toy()
    src = tmp_path / "model.npz"
    proof = tmp_path / "bounds.npz"
    np.savez(src, **a)
    np.savez(proof, **p)
    result = run(src, sha256(src), proof)
    assert result["source"] == sha256(src) and result["witness"] == sha256(proof)
    with pytest.raises(ValueError, match="checksum"):
        run(src, sha256(proof), proof)
