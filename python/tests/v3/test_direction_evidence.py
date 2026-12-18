"""Training-only directional evidence, observability and one-step physical limits."""

import numpy as np
import pytest

from scripts.v3.direction_evidence import (
    BASELINE,
    DT,
    EFFECTIVE,
    MARGIN,
    applied_before,
    displacement,
    finite_direction,
    observed,
    progress_bounds,
    sign_counts,
)


def sample(odor, wind):
    raw = np.asarray(odor, dtype=np.float64)
    code = np.zeros((*raw.shape[:-1], 298))
    code[..., 296:298] = 1.0
    code[..., 292:294] = wind
    rates = raw[..., :, None] ** 2 / (raw[..., :, None] ** 2 + np.array([0.04, 0.11]) ** 2)
    code[..., 288:292] = rates.reshape(*code.shape[:-1], 4)
    return raw, code


def test_sign_matches_two_receptor_types_and_reflection():
    rng = np.random.default_rng(737)
    odor = np.exp(rng.normal(-2.0, 0.47, (9, 3, 2)))
    wind = rng.uniform(-1.0, 1.0, odor.shape)
    q = observed(*sample(odor, wind))
    other = observed(*sample(odor[..., ::-1], wind[..., ::-1]))
    assert q.available.all() and q.stable.all()
    np.testing.assert_allclose(q.recovered, q.score, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(other.score, -q.score, atol=1e-12, rtol=0.0)
    np.testing.assert_array_equal(q.selected, other.selected)
    np.testing.assert_array_equal(q.finite, -other.finite)
    assert np.isclose(MARGIN, 0.30)


def test_true_detector_and_two_validity_flags():
    odor = np.array([[1.0e-3, 0.0], [0.21, 0.002], [0.5, 0.022], [0.2, 0.012], [0.0, 0.0]])
    x, c = sample(odor, [-0.7, 0.7])
    c[0, 288:292] = [0.99, 0.96, 0.05, 0.01]
    c[1, 296] = 0.0
    c[2, 297] = 0.0
    result = observed(x, c)
    assert result.available.tolist() == [False, False, False, True, False]
    for values in (result.score, result.narrow, result.finite, result.recovered):
        assert not values[~result.available].any()
    assert not result.stable[4]


@pytest.mark.parametrize("value", [-1.0, np.inf, np.nan])
def test_rejects_nonphysical_inputs(value):
    raw, code = sample([[0.15, 0.2]], [0.1, -0.2])
    raw[0, 0] = value
    with pytest.raises(ValueError):
        observed(raw, code)


def test_finite_width_for_mixtures_with_unknown_moving_source():
    rng = np.random.default_rng(402)
    ages = rng.uniform(0.1, 20.0, (128, 27))
    lateral = rng.uniform(-2.0, 2.0, (len(ages), 1))
    up = rng.uniform(-0.5, 0.5, (len(ages), 1))
    move = rng.uniform(-0.2, 0.2, ages.shape) * ages
    location = lateral - up * ages - move
    factors = rng.uniform(0.1, 1.0, ages.shape)
    width2 = 0.10**2 + 2 * EFFECTIVE * ages

    def reading(side):
        return (factors * np.exp(-((location - side * BASELINE * 0.5) ** 2) / (2 * width2))).sum(
            axis=1
        )

    ratio = np.log(reading(1) / reading(-1))
    signed = finite_direction(ratio, up[:, 0])
    assert (signed != 0).sum() >= 4
    assert ((signed * lateral[:, 0]) >= 0).all()
    assert finite_direction(np.array([0.0, 0.0]), np.array([-0.4, 0.4])).tolist() == [0, 0]
    with pytest.raises(ValueError):
        finite_direction(1.0, 0.2, width=-0.01)


def test_balance_counts_episodes_before_averaging_sides():
    allowed = np.array([[1, 1, 1], [1, 0, 1], [1, 0, 1]], dtype=bool)
    score = np.array([[1, -1, 0], [1, 0, -1], [1, 0, 1]])
    b = np.tile([0.2, 0.1, -0.2], (3, 1))
    result = sign_counts(score, b, allowed)
    assert (result["steps"], result["episodes"], result["correct"], result["tied"]) == (7, 3, 4, 1)
    assert result["balanced"] == pytest.approx((0.5 + 1.0 / 3) / 2)
    assert sign_counts(score, b, allowed & (b > 0))["balanced"] is None


def test_rounding_carry_and_dropout_follow_original_command_convention():
    cmd = np.tile(np.array([0.49, -1.0]), (5, 1, 1))
    x = applied_before(cmd, np.array([[True], [True], [False], [True], [True]]))
    np.testing.assert_allclose(
        x[:, 0], [[0, 0], [0.05, -0.15], [0.10, -0.30], [0, 0], [0.05, -0.15]], rtol=0, atol=3e-8
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_bounds_contain_every_velocity_sample(sign):
    d = np.array([0.339, 1.5, 2.63])
    b = np.array([0.86, 1.84, 2.50]) * sign
    prev = np.array([[0.26, -0.4], [0.49, 1.5], [0.0, -1.4]])
    p = d * np.exp(1j * b) + np.array([0.009, 0.01j, -0.01j])
    lower, upper = progress_bounds(d, b, p, prev)
    assert np.all(lower < upper)
    for a in np.linspace(-1, 1, 9):
        for w in np.linspace(-1, 1, 9):
            speed = np.clip(prev + [a * DT, w * 3.0 * DT], [0.0, -1.5], [0.5, 1.5])
            moved, turn = displacement(speed)
            progress = (abs(b) - abs(np.angle((p - moved) / turn))) / DT
            assert (progress <= upper + 1e-10).all() and (progress >= lower - 1e-10).all()
    with pytest.raises(ValueError):
        progress_bounds(d, b, np.zeros(3), prev)
    with pytest.raises(ValueError):
        progress_bounds(d, np.zeros(3), d, prev)
