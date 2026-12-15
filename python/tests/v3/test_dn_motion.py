"""Synthetic controls for the offline movement diagnosis. Never need the private packets."""

from types import SimpleNamespace

import numpy as np
import pytest
from flytrack_v3.circuit import STEER

from scripts.v3 import motion_archive as archive
from scripts.v3 import motion_probe as probe
from scripts.v3 import motion_stimulus as stimulus
from scripts.v3.phase_probe import PAIRS


def readout():
    ids = tuple(reversed([x for pair in STEER.values() for x in pair]))
    return archive.Readout(
        ids,
        np.arange(10),
        np.full(10, 2.0),
        np.array([-0.2, 0.12]),
        np.arange(5, dtype=float),
        np.array([-0.1, 0.4]),
    )


def test_readout_uses_body_order_and_two_frozen_sums():
    motor = readout()
    x = motor.center + np.ones(10) * 2
    x[motor.ids.index(STEER["DNb05"][0])] += 4
    z, logits = motor.reconstruct(x)
    np.testing.assert_allclose(motor.sums(z), [2, 4])
    np.testing.assert_allclose(logits, [-0.02, 6.4])


def test_decomposition_has_no_order_or_side_dependence():
    rng = np.random.default_rng(784)
    a, b = rng.normal(size=(2, 30, 10))
    motor = readout()
    first = probe.decompose(motor, a, b)
    second = probe.decompose(motor, b, a)
    np.testing.assert_allclose(first, -np.asarray(second))
    frozen = motor.speed_w.copy()
    a[:, motor.speed_idx[:2]] = b[:, motor.speed_idx[:2]]
    p09, _ = probe.decompose(motor, a, b)
    np.testing.assert_array_equal(p09, 0)
    np.testing.assert_array_equal(motor.speed_w, frozen)


def test_odor_rule_exactly_respects_raw_detection_and_bilateral_history():
    x = np.array([[0.001, 0.0002], [0, 0.00101]])
    y = archive.odor_features(x)
    np.testing.assert_array_equal(y[:, 2], [0, 1])
    np.testing.assert_allclose(y[:, :2], np.log1p(x / 0.001))
    with pytest.raises(ValueError):
        archive.odor_features(-x)


def test_detection_agrees_with_teacher_at_nearest_float32():
    # The nearest float32 to 0.001 is *above* the teacher's float64 threshold.
    x = np.float32(0.001)
    vals = np.array([[x, 0], [0, np.nextafter(x, np.float32(0))]], dtype=np.float32)
    assert archive.odor_features(vals)[:, 2].tolist() == [1.0, 0.0]


def test_history_excludes_now_future_and_previous_episode():
    a = np.arange(200, dtype=float).reshape(2, 100, 1)
    row = np.array([1])
    tick = np.array([45])
    wanted = [[142.0, 134.5, 124.5]]
    a[1, :5] = 0
    a[1, 45:] = 1e6
    np.testing.assert_array_equal(archive.causal_means(a, row, tick), wanted)
    with pytest.raises(ValueError, match="incomplete"):
        archive.causal_means(a, row, tick - 6)


def test_samples_never_admit_post_terminal_steps_or_pre_occlusion_history():
    n = 3
    shape = (n, 1200)
    t = {k: np.zeros(shape) for k in ("d", "bearing", "outward", "closing")}
    t.update(live=np.ones(shape, bool), valid=np.ones((*shape, 4)))
    t.update({k: np.zeros((*shape, 2)) for k in ("odor", "command", "applied")})
    t["live"][0, 201:] = False
    t["valid"][1, 160, 2] = 0
    t["d"][:] = 0.6
    t["d"][2, 200] = 2.1
    t["bearing"][2, 205] = -0.9
    t["valid"][1, 211, 2] = 0
    t["applied"][0, 199, 0] = 0.267
    t["applied"][0, 200, 0] = 0.311
    rows = [dict(episode_seed=i, scenario="occlusion") for i in range(n)]
    s = archive.closed_samples(t, np.zeros((*shape, 10)), rows, "occlusion", 1)
    assert s["tick"][s["seed"] == 0].tolist() == [200]
    assert s["prior"][0, 0] == 0.267
    assert s["tick"][s["seed"] == 1].min() == 205
    assert not np.any((s["seed"] == 1) & (s["tick"] >= 211) & (s["tick"] <= 251))
    assert s["tick"][s["seed"] == 2].min() == 210
    assert s["tick"].max() == 755


def test_target_outward_does_not_imply_growing_range():
    t = dict(
        live=np.ones((1, 3), bool),
        outward=np.full((1, 3), 0.2),
        bearing=np.zeros((1, 3)),
        applied=np.array([[[0.25, 0], [0.12, 0], [0.31, 0]]]),
        closing=np.array([[0, 0.05, -0.08]]),
    )
    assert archive.verify_kinematics(t) < 1e-10
    t["closing"][0, 1] = -0.08
    with pytest.raises(ValueError, match="clock"):
        archive.verify_kinematics(t)


def pool():
    return dict(
        d=np.array([0.40, 0.44, 0.44, 0.45]),
        b=np.zeros(4),
        odor=np.zeros((4, 3)),
        tick=np.array([240, 280, 310, 315]),
        seed=np.array([4, 4, 5, 5]),
        motion=np.zeros(4, int),
        block=np.zeros(4, int),
        outward=np.array([0.03, -0.03, -0.02, -0.03]),
        separation=np.zeros(4),
    )


def test_matching_no_overlap_no_order_flips_or_different_blocks():
    x = pool()
    keep = np.ones(4, bool)
    assert probe.match(x, keep, "outward").tolist() == [[0, 3]]
    x["tick"][1] += 1
    assert probe.match(x, keep, "outward").tolist() == [[0, 1]]
    assert probe.match(x, keep, "separation").shape == (0, 2)
    x["command"] = np.arange(4) * 100
    x["dn"] = np.random.default_rng(0).normal(size=(4, 10))
    assert probe.match(x, keep, "outward").tolist() == [[0, 1]]
    x["block"][0] += 1
    assert not len(probe.match(x, keep, "outward"))


@pytest.mark.parametrize("variable", ["distance", "bearing", "detect", "left", "right", "motion"])
def test_matching_respects_every_caliper(variable):
    x = pool()
    if variable == "distance":
        x["d"][0] = 0.35
    if variable == "bearing":
        x["b"][:] = np.deg2rad([6, -6, -6, -6])
    if variable == "detect":
        x["odor"][0, 2] = 1
    if variable == "left":
        x["odor"][0, 0] = 0.251
    if variable == "right":
        x["odor"][0, 1] = 0.251
    if variable == "motion":
        x["motion"][0] = 1
    assert not len(probe.match(x, np.ones(4, bool), "outward"))


def test_penalty_and_scale_come_from_fit_rows_only():
    x = np.arange(8)[:, None]
    label = x * 2 + 1
    p = probe.ridge(x, label, np.ones(len(x)), np.array([[10], [1e7]]))
    np.testing.assert_allclose(p[0, 0], 8 + (10 - 3.5) * 2 / 1.01)
    with pytest.raises(ValueError, match="overlapping"):
        probe.predict({"seed": np.array([1, 2])}, {"seed": np.array([2, 3])}, None)


def test_variance_and_uncertainty_use_episodes_and_seed_blocks():
    x = dict(
        outward=np.array([2.0, 2.0, 2.0, -2.0]),
        motion=np.zeros(4),
        seed=np.array([5, 5, 5, 6]),
        block=np.array([0, 0, 0, 0]),
    )
    pred = {"context": np.zeros((4, 2)), "context+dn10": np.column_stack([x["outward"]] * 2)}
    s = probe.r2_stats(x, np.ones(4, bool), pred, 0)
    assert (s["n"], s["episodes"], s["blocks"]) == (4, 2, 1)
    assert s["r2"]["context"] == {"value": 0.0, "ci": None}
    assert s["increment"]["context+dn10"] == {"value": 1.0, "ci": None}
    const = probe.r2_stats(x, x["outward"] > 0, pred, 0)
    assert const["r2"]["context"]["value"] is None
    assert probe.r2_stats(x, np.zeros(4, bool), pred, 0)["r2"] == {}
    np.testing.assert_array_equal(probe.concordance(np.array([-1, 0, 1])), [0, 0.5, 1])
    stats = probe.paired_stats(np.repeat(np.arange(12), 2), {"opposing": np.tile([-1.0, 1.0], 12)})
    assert stats["opposing"]["ci"] == [0, 0]


def test_endpoint_roles_are_not_reversed_using_test_labels():
    x = np.tile([-1.0, 1.0], 6)[:, None]
    flip = x.copy()
    flip[2::4], flip[3::4] = 1, -1
    r = stimulus.open_ranks(dict(dn10=x, flip=flip, speed=-x, identical=np.zeros_like(x)))
    np.testing.assert_array_equal(r["dn10"], 1)
    np.testing.assert_array_equal(r["flip"], 0)
    np.testing.assert_array_equal(r["fixed"], 0)
    np.testing.assert_array_equal(r["identical"], 0.5)
    np.testing.assert_array_equal(r["speed"], 1)


def paired():
    n = 4
    a = {
        k: np.zeros((len(PAIRS), n, 60, 2, cols))
        for k, cols in (("sensors", 4), ("receptors", 6), ("dn", 10), ("latent", 2), ("command", 2))
    }
    a.update(
        fixture_plume=np.zeros((60, 2 * n, 2)),
        fixture_antennae=np.zeros((60, 2 * n, 2)),
        fixture_closing=np.repeat([0.32, -0.08], n),
        fixture_gap=np.full((2 * n, 60), 0.64),
        fixture_bearing=np.zeros(2 * n),
    )
    a["fixture_gap"][:, -2] += a["fixture_closing"] * 0.05
    a["sensors"][PAIRS.index("trend"), :, 0, 0, 0] = 1
    return a


def test_endpoint_geometry_placebo_and_equal_input_checks():
    a = paired()
    assert stimulus.validate_pair(a) == 4
    a["fixture_gap"][0, -1] += 0.001
    with pytest.raises(AssertionError):
        stimulus.validate_pair(a)
    for pair, field in (("trend", "sensors"), ("placebo", "dn"), ("motion", "sensors")):
        a = paired()
        a[field][PAIRS.index(pair), 0, -1, 1, 0] = 0.01
        with pytest.raises(AssertionError):
            stimulus.validate_pair(a)


def test_bad_packet_is_rejected_before_deserialization(tmp_path):
    (tmp_path / "verification.zip").write_bytes(b"not a verified receipt")
    with pytest.raises(ValueError, match="unverified Step 2"):
        archive.Study(tmp_path)
    sample = SimpleNamespace(
        root=tmp_path,
        receipt=lambda arm: {"bytes": 42},
        models={"vo2": {"arm": "vo2", "revision": archive.REV}},
    )
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "vo2-eval.zip").write_bytes(b"fake")
    with pytest.raises(ValueError, match="unverified Step 2"):
        archive.Study.archive(sample, "vo2")


def test_exhaustive_support_bounds_and_excludes_reused_episodes():
    from scripts.v3.motion_support import support

    x = pool()
    keep = np.ones(4, bool)
    x["block"] = np.arange(4)
    assert not len(probe.match(x, keep, "outward"))
    for sign in [1, -1]:
        data = {**x, "outward": sign * x["outward"]}
        u = support(data, keep, "outward")
        assert (u["edges"], u["upper"], u["same_episodes"]) == (1, 1, 0)
        assert support(data, keep, "separation")["upper"] == 0
    x["tick"][1] = 290
    u = support(x, keep, "outward")
    assert (u["edges"], u["upper"], u["same_episodes"]) == (2, 1, 1)


def test_within_centers_each_episode_after_prediction():
    from scripts.v3.motion_support import centered

    x = dict(
        seed=np.array([4, 4, 4, 5, 5, 5]),
        motion=np.array([0, 0, 1, 0, 0, 0]),
        outward=np.array([2.0, 4.0, 8.0, 3.0, 3.0, 6.0]),
    )
    q = np.column_stack([x["outward"] + 1, x["outward"] - 1])
    p = {"dn10": q.copy()}
    mask = np.ones(6, bool)
    d, y, k = centered(x, p, mask, "outward")
    np.testing.assert_array_equal(k, [True, True, False, True, True, True])
    np.testing.assert_allclose(d["outward"][k], [-1.0, 1.0, -1.0, -1.0, 2.0])
    np.testing.assert_allclose(y["dn10"][k, 0], d["outward"][k])
    np.testing.assert_array_equal(q, p["dn10"])
    assert mask.all() and x["outward"][0] == 2
