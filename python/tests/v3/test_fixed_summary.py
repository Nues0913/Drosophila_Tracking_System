"""Numerical and missing-cell checks on the paired, locked evaluation."""

import json

import pytest

from scripts.v3 import fixed_summary as s


def test_seed_is_unit_and_missing_test_retains_its_holm_slot():
    a = {i: 0.2 for i in s.SEEDS}
    b = {i: 0.1 for i in s.SEEDS}
    stats = s.compare_family({"uniform": (a, b, 0.10, 0), "missing": (a, {}, 0.1, 0)})
    assert stats["uniform"]["p_value"] == 1 / 32
    assert stats["uniform"]["p_holm"] == 2 / 32
    assert stats["uniform"]["degenerate"]
    assert not stats["uniform"]["passed"]
    assert stats["missing"]["passed"] is None
    assert stats["missing"]["p_holm"] is None
    assert s.compare_family({"only": (a, b, 0.10, 0)})["only"]["passed"]
    assert not s.compare_family({"only": (a, b, 0.11, 0)})["only"]["passed"]
    a[1] = 0.9
    assert s.compare_family({"only": (a, b, 0.1, 0)})["only"][
        "without_pilot_mean"
    ] == pytest.approx(0.1)


def test_noninferiority_is_relative_to_minus_five_points():
    a = {i: 0.27 + 0.01 * i for i in s.SEEDS}
    b = {i: a[i] + 0.04 for i in s.SEEDS}
    assert s.compare_family({"gc": (a, b, None, 0.05)})["gc"]["passed"]
    assert not s.compare_family({"gc": (a, b, None, 0)})["gc"]["passed"]
    b[1] = float("nan")
    with pytest.raises(ValueError):
        s.compare_family({"invalid": (a, b, None, 0)})


def episode(seed, number, trial="main"):
    x = dict(
        train_seed=seed,
        world="wind",
        motion="curved" if number < 100 else "wander",
        scenario="occlusion",
        episode_seed=number % 100,
        trial=trial,
        snapshot_xy=[1.0, 1.0],
        during_tracking_fraction=0.8 if trial == "occlusion_baseline" else 0.45,
        outcome="success",
        collision=False,
        tracking_fraction=0.86,
        mean_speed_m_s=0.21,
        fixed_window_tracking=0.7,
        survived_occlusion=True,
        yaw=dict(deviation=None),
        reacquisition_censored=False,
        reacquisition_time_s=2.0,
    )
    for k in ("before", "gap", "after"):
        x[k + "_tracking_fraction"] = 0.9
    for k in ("occluded", "close", "distant", "aligned_distant"):
        x[k + "_speed"] = dict(n=50, total=10.0)
    return x


def test_e1_requires_exact_pairing_and_a_centimetre_bound():
    data = {("VO3", i): [episode(i, n, t) for t in s.E1 for n in range(200)] for i in s.SEEDS}
    result = s.e1(data, "VO3")
    assert result["premise"]["1-rotate_wind"]["matched"] == 200
    assert result["tests"]["swap_odor"]["difference"]["mean"] == pytest.approx(0.35)
    data["VO3", 3][200]["snapshot_xy"] = [1.01001, 1.0]
    result = s.e1(data, "VO3")
    assert not result["premise"]["3-swap_odor"]["eligible"]
    assert result["tests"]["swap_odor"]["passed"] is None
    data["VO3", 3].pop()
    with pytest.raises(ValueError, match="identical"):
        s.e1(data, "VO3")


def test_transitions_only_on_identical_episodes_and_motion():
    rows = [episode(1, k) for k in (0, 1, 100)]
    after = [dict(r) for r in rows]
    after[0]["outcome"] = "target"
    rows[1]["outcome"] = "too_far"
    x = s.transitions(rows, after)
    assert x["lost"] == x["new"] == 1 and x["table"]["success"]["success"] == 1
    with pytest.raises(ValueError):
        s.transitions(rows, after[::-1])
    rows[2]["motion"] = "curved"
    with pytest.raises(ValueError):
        s.transitions(rows, after)


def test_reacquisition_is_censored_at_22_and_early_contact_is_separate():
    rows = [episode(1, i) for i in range(3)]
    rows[1].update(reacquisition_censored=True, reacquisition_time_s=None)
    rows[2].update(
        reacquisition_censored=None,
        reacquisition_time_s=None,
        outcome="target",
        collision=True,
        survived_occlusion=False,
        yaw=dict(deviation=40, recovered4=None),
    )
    x = s.profile(rows)
    assert x["at_risk"] == 2 and x["ended_before_release"] == 1
    assert x["censored_fraction"] == 0.5 and x["restricted_reacquisition_s"] == 12
    assert x["censored4"] == 1 and x["recovered4"] == 0
    assert x["outcomes"]["target"] == 1
    assert x["speed"]["distant"]["mean_m_s"] == pytest.approx(0.2)


def test_unknown_and_missing_cannot_pass():
    assert s.family("NVIDIA A100-SXM4-40GB") == s.family("NVIDIA A100-SXM4-80GB")
    with pytest.raises(ValueError):
        s.family("NVIDIA GeForce RTX 3090 Ti")
    empty = s.analyze({})
    assert all(v is None for v in empty["decisions"].values())
    assert len(empty["missing"]) == 40
    json.dumps(empty, allow_nan=False)
