"""Rational certificates are conditional on a finite target, not episode scores."""

import json
from fractions import Fraction

import numpy as np
import pytest

from scripts.v3.dn_certificate import (
    PAIRS,
    blocks,
    bounds,
    digest,
    propose,
    run,
    unrestricted,
    verify,
    verify_null,
)


def simple():
    return np.ones((2, 1)), np.array([0.0, 2.0]), np.array([0.0]), np.array([1.0])


def test_dual_separator_and_independent_primal():
    lo, hi = bounds(*simple(), np.array([0.75]), np.array([-1.0, 1.0]))
    assert lo == 1 and hi == Fraction(5, 4)
    lo2, hi2 = bounds(*simple(), np.array([0.75]), np.array([-4.0, 4.0]))
    assert (lo2, hi2) == (lo, hi)
    assert bounds(*simple(), np.array([0.75]), np.array([1.0, -1.0]))[0] == 0


def test_exact_subnormal_outside_the_box():
    x = np.nextafter(0.0, 1.0)
    lo, hi = bounds(
        np.array([[1.0]]), np.array([x]), np.zeros(1), np.zeros(1), np.zeros(1), np.ones(1)
    )
    assert lo == hi == Fraction(1, 2**1074)


def test_solver_is_optional_and_does_not_determine_the_bound():
    a = simple()
    proposed = propose(*a)
    assert bounds(*a, *proposed) == (1, 1)
    # A zero witness is safe but uninformative.
    lo, hi = bounds(*a, np.array([0.5]), np.zeros(2))
    assert lo == 0 and hi == Fraction(3, 2)


def test_gain_limit_is_applied_for_either_sign():
    for sign in (-1.0, 1.0):
        lo, hi = bounds(
            np.array([[sign]]),
            np.array([2.0]),
            np.array([-0.5]),
            np.array([0.5]),
            np.array([sign * 0.5]),
            np.ones(1),
        )
        assert lo == hi == Fraction(3, 2)


@pytest.mark.parametrize(
    "trial",
    [
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([1.001]),
        np.ones((1, 1)),
        np.zeros(1, dtype=np.int32),
        np.array([-0.01]),
    ],
)
def test_invalid_primal(trial):
    with pytest.raises(ValueError):
        bounds(*simple(), trial, np.zeros(2))


def test_refuse_bad_system_or_witness():
    a, b, lo, hi = simple()
    for args in (
        (a, b[:1], lo, hi),
        (a, np.array([np.nan, 0.0]), lo, hi),
        (a, b, hi, lo),
        (a.astype("f4"), b, lo, hi),
    ):
        with pytest.raises(ValueError):
            bounds(*args, lo, np.zeros(2))
    with pytest.raises(ValueError):
        bounds(a, b, lo, hi, lo, np.array([0.0, np.inf]))
    with pytest.raises(ValueError):
        list(blocks(a, b, lo, hi))


def synthetic():
    C = np.zeros((360, 10, 415))
    for k, pair in enumerate(PAIRS.values()):
        C[0, pair[0], 83 * k : 83 * (k + 1)] = 1.0
    b = np.zeros((360, 10))
    b[2, 0] = 1.0
    return C, b, np.full(415, -0.18), np.full(415, 0.3)


def test_disallow_an_extra_or_shared_gain():
    C, b, lo, hi = synthetic()
    assert len(list(blocks(C, b, lo, hi))) == 5
    C[0, 9, 0] = 1.0
    with pytest.raises(ValueError, match="cross"):
        list(blocks(C, b, lo, hi))
    C[:, :, 0] = 0
    with pytest.raises(ValueError, match="unaccounted"):
        list(blocks(C, b, lo, hi))
    with pytest.raises(ValueError, match="incomplete"):
        verify((C, b, lo, hi), {})


def test_verify_file_without_policy_or_optimizer(tmp_path):
    C, b, lo, hi = synthetic()
    p = tmp_path / "study.npz"
    np.savez_compressed(p, C=C, raw=b, lo=lo, hi=hi)
    evidence = {}
    for name, data in blocks(C, b, lo, hi):
        evidence[name + "_point"] = np.zeros(83)
        evidence[name + "_dual"] = data[1]
    test = tmp_path / "archive.npz"
    np.savez_compressed(test, **evidence)
    with pytest.raises(ValueError, match="checksum"):
        run(p, "0" * 64, test, False)
    result = run(p, digest(p), test, False)
    v = result["pairs"]
    assert v["DNb05"]["lower"] == "1" and v["DNb05"]["upper"] == "1"
    assert sum(t["positive"] for t in v.values()) == 1
    with pytest.raises(FileExistsError):
        run(p, digest(p), test, True)


def test_exact_null_without_any_gain_box():
    a, b, *_ = simple()
    assert verify_null(a, b, [0, 1], ["-1", "1"], np.ones(1)) == (1, 1)
    assert verify_null(a, b, [1, 0], [str(10**555), str(-(10**555))], np.array([-1.0])) == (1, 3)
    a[0, 0] = np.nextafter(1.0, 0.0)
    with pytest.raises(ValueError, match="exact"):
        verify_null(a, b, [0, 1], ["-1", "1"], np.ones(1))


@pytest.mark.parametrize(
    "rows,coeff",
    [
        ([], []),
        ([0, 1], ["-1"]),
        ([0, 2], ["-1", "1"]),
        ([-1, 1], ["-1", "1"]),
        ([True, 0], ["1", "-1"]),
        ([1, 1], ["-1", "1"]),
        ([1, 0], ["0", "0"]),
        ([0, 1], ["-1", "-1"]),
        ([0, 1], ["1", "-1"]),
        ([0, 1], ["-1", "1.0"]),
        ([0, 1], [-1, 1]),
        ([1, 0], ["+1", "-1"]),
    ],
)
def test_refuse_malformed_null(rows, coeff):
    with pytest.raises(ValueError):
        verify_null(*simple()[:2], rows, coeff, np.ones(1))


def test_file_bound_to_pair_and_system(tmp_path):
    system = synthetic()
    path = tmp_path / "null.json"
    record = dict(
        pair="DNb05", system="h", rows=[5], integers=["1"], primal=[0.0] * 83, lower="1", upper="1"
    )
    path.write_text(json.dumps(record))
    assert unrestricted(system, "h", path)["support"] == 1
    for key, value in (
        ("pair", "DNa02"),
        ("pair", "made up"),
        ("system", "k"),
        ("upper", "2"),
        ("lower", "0"),
        ("primal", [0.0]),
        ("rows", [6]),
    ):
        path.write_text(json.dumps({**record, key: value}))
        with pytest.raises(ValueError):
            unrestricted(system, "h", path)
