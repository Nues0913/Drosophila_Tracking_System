"""Offline D3 range-check tests. No weights, runtime, or cloud resources required."""

import numpy as np
import pytest

from scripts.v3.range_evidence import (
    HALF,
    LOG_X,
    LOG_Y,
    MASS,
    Proximity,
    balanced_auc,
    filament_sum,
    measure,
    past,
    quadrature,
)


def test_discrete_filaments_against_scalar_loop():
    rng = np.random.default_rng(180832)
    p = rng.uniform(-1, 1, (13, 2))
    v = rng.uniform(-0.7, 0.7, p.shape)
    ages = np.array([0.05, 0.15, 0.25, 0.65, 1.95, 10.05, 19.95])
    left, right = filament_sum(p, v, ages)
    for y, received in ((HALF, left), (-HALF, right)):
        for point, flow, val in zip(p, v, received, strict=True):
            c = 0.0
            for age in ages:
                delta = point + age * flow - np.array([0.0, y])
                var = 0.01 + 0.08 * age
                c += MASS * np.exp(-(delta @ delta) / (2 * var)) / (2 * np.pi * var)
            assert val == pytest.approx(c, rel=1.0e-12, abs=1.0e-28)


@pytest.mark.parametrize("ages", [[], [-0.2], [np.nan], [np.inf]])
def test_reject_invalid_ages(ages):
    with pytest.raises(ValueError, match="geometry"):
        filament_sum([[0.2, 0.5]], [[0.0, 0.2]], ages)


def sample(odor):
    x = np.asarray(odor, dtype=np.float64)
    code = np.zeros((*x.shape[:-1], 298))
    code[..., 292:294] = 0.7
    code[..., 296:298] = 1.0
    return x, code


def fixture():
    a = np.ones((3, len(LOG_X), len(LOG_Y)), dtype=np.float32)
    return Proximity(a, 0.625 * a, 10, 5)


def test_abstain_on_missing_raw_threshold_and_outside_table():
    odor, code = sample(
        [
            [0.001, 0.001],
            [0.00102, 0.001],
            [0.13, 0.055],
            [0.02, 0.0],
            [0.1, 1.0e-10],
            [0.1, 0.25],
            [0.01, 0.01],
        ]
    )
    code[2, 296] = 0.0
    code[5, 297] = 0.0
    value, support = fixture().sense(odor, code)
    np.testing.assert_array_equal(support, [False, True, False, False, False, False, True])
    np.testing.assert_array_equal(value, support * 0.625)
    assert not fixture().sense(odor, np.zeros_like(code))[1].any()
    code[:, 292:294] = 0.0
    assert not fixture().sense(odor, code)[1].any()


def test_never_consult_pose_or_visible_features():
    odor, code = sample([[0.11, 0.12], [0.02, 0.03]])
    model = fixture()
    known = model.sense(odor, code)
    code[:, :292] = np.nan
    assert all(np.array_equal(a, b) for a, b in zip(known, model.sense(odor, code), strict=True))
    code[0, 292] = np.nan
    with pytest.raises(ValueError, match="observation"):
        model.sense(odor, code)


def test_invalid_grid_rejected():
    with pytest.raises(ValueError, match="mirror"):
        quadrature(nwind=9)
    a = fixture().mass
    with pytest.raises(ValueError, match="inconsistent"):
        Proximity(a * 0.5, a, 7, 6)


def test_field_plane_is_mirror_symmetric():
    model = quadrature(nwind=8, ndist=15, nbearing=8, nmotion=6)
    assert model.total == 8 * 15 * 8 * 6
    for a in (model.near, model.mass):
        for i in range(len(a)):
            np.testing.assert_array_equal(a[i], a[-i, :, ::-1])
    odor, code = sample([[0.4, 0.37], [0.9, 0.6], [0.2, 0.2], [0.03, 0.05]])
    code[:, 292:294] = [[0.9, 0.4], [-0.8, 0.3], [0.4, 0.4], [0.5, -0.3]]
    y, s = model.sense(odor, code)
    reflected = code.copy()
    reflected[:, 292:294] = code[:, [293, 292]]
    z, t = model.sense(odor[:, ::-1], reflected)
    assert s.any()
    np.testing.assert_array_equal(s, t)
    np.testing.assert_allclose(y, z, atol=1.0e-6)


def test_history_is_causal_and_excludes_gaps():
    x = np.ones(24, dtype=bool)
    x[6] = False
    actual = past(x, 5) > 0.99999
    expected = np.array([i >= 4 and x[max(0, i - 4) : i + 1].all() for i in range(len(x))])
    np.testing.assert_array_equal(actual, expected)
    x[15:] = False
    np.testing.assert_array_equal((past(x, 5) > 0.99999)[:15], expected[:15])
    with pytest.raises(ValueError, match="history"):
        past(x, 0)


def test_auc_balances_episodes_and_counts_ties():
    x = np.array([[3.0, 2.0, 2.0], [3.0, 0.0, 1.0], [3.0, 0.0, 20.0], [3.0, 0.0, 0.0]])
    yes = np.zeros_like(x, dtype=bool)
    yes[:, 0] = True
    yes[0, 1] = True
    no = np.zeros_like(yes)
    no[:3, 2] = True
    # An equal mixture of the four 3s and the single 2, vs uniform {1,2,20}.
    assert balanced_auc(x, yes, no) == pytest.approx((2 + 1.5) / 6)
    assert balanced_auc(x, no, yes) == pytest.approx(1 - (2 + 1.5) / 6)
    s = measure(x, yes, no)
    assert s["paired"] == 0 and s["matched"] is None
    assert s["positive"]["episodes"] == 2 and s["negative"]["n"] == 3
    assert balanced_auc(x, yes, np.zeros_like(no)) is None
    with pytest.raises(ValueError, match="overlap"):
        balanced_auc(x, yes, yes)


def test_auc_is_not_the_pooled_step_result():
    val = np.zeros((20, 2))
    val[:10, 0] = 1.0
    val[:10, 1] = -1.0
    pos = np.zeros_like(val, dtype=bool)
    pos[:10, 0] = True
    pos[:5, 1] = True
    neg = np.zeros_like(pos)
    neg[10:, :] = True
    r = measure(val, pos, neg)
    assert r["paired"] == 2
    assert r["auc"] == pytest.approx(0.5)
    assert r["matched"] == pytest.approx(0.5)
