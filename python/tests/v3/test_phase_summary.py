"""Tests for reconstruction of the fixed, paired Step 1 mechanism panel."""

import numpy as np
import pytest

from scripts.v3.phase_pairs import (
    check_actions,
    comparison,
    escapes,
    pool,
    radial_parts,
    rates,
    states,
    subset,
    transitions,
)
from scripts.v3.phase_response import cue_diagnostic, distances, latency, response
from scripts.v3.phase_summary import check_gate


def trajectory(n=100, v=0.22):
    return dict(
        active=np.ones(n, dtype=bool),
        live=np.ones(n, dtype=bool),
        d=np.ones(n) * 1.5,
        bearing=np.zeros(n),
        closing=np.ones(n) * 0.01,
        outward=np.ones(n) * 0.21,
        valid=np.ones((n, 4)),
        odor=np.zeros((n, 2)),
        latent=np.zeros((n, 2)),
        command=np.tile([v, 0.0], (n, 1)),
        applied=np.tile([v, 0.0], (n, 1)),
        DNp09=np.zeros(n),
        DNb05=np.zeros(n),
    )


def episode(seed, outcome):
    return dict(
        world="wind",
        motion="curved",
        scenario="occlusion",
        episode_seed=seed,
        success=outcome == "success",
        collision=outcome in ("target", "wall", "both"),
        outcome=outcome,
        mean_speed_m_s=0.2,
        window_hits=480 if outcome == "success" else 0,
        valid_start=True,
    )


def test_both_directions_with_id_checks():
    a = [episode(1, "target"), episode(2, "too_far"), episode(3, "success"), episode(4, "wall")]
    b = [episode(4, "both"), episode(3, "target"), episode(1, "too_far"), episode(2, "success")]
    t = transitions(a, b)
    assert t["transition"] == {
        "target->too_far": 1,
        "too_far->success": 1,
        "success->target": 1,
        "wall->both": 1,
    }
    assert t["success"] == t["collision"] == dict(gained=1, lost=1)
    assert rates(b)["contact"] == 2 and rates(b)["window_pct"] == 20.0
    with pytest.raises(ValueError):
        transitions(a, b[:-1])
    with pytest.raises(ValueError):
        transitions(a, [*a, b[0]])


def test_recovery_deadline_and_censoring():
    d = trajectory()
    d["bearing"][:4] = 0.9
    assert escapes(d)["status"] == "no_exit"
    d["bearing"][:75] = 0.9
    d["d"][20:] = 2.1
    event = escapes(d)
    assert event["order"] == "turn_first" and event["recovery_s"] == 4.0
    d["bearing"][75] = 0.9
    assert escapes(d)["status"] == "unrecovered"
    d["live"][79:] = False
    assert escapes(d)["status"] == "censored"
    d["bearing"][:25] = 0.0
    assert escapes(d)["order"] == "range_first"


def test_odor_threshold_invalid_and_alignment():
    x = trajectory()
    x["odor"][:3, 0] = [0.001, 0.001001, 1.0e-12]
    x["valid"][3, 2] = 0
    x["bearing"][4] = 0.8
    x["d"][5] = 2.01
    x["active"][6] = False
    masks, _ = states(x)
    assert masks["far_lost"][:7].tolist() == [True, False, True, False, False, False, False]
    assert masks["far_detect"].sum() == 1


def test_symmetric_projection_terms():
    a = trajectory(10)
    b = trajectory(10, 0.20)
    b["bearing"][1:] = np.pi / 2
    b["outward"][:] = 0.23
    change = radial_parts(a, b)
    assert change["speed"][0] == pytest.approx(-0.02)
    assert change["heading"][0] == 0
    assert change["speed"][1] == pytest.approx(-0.01)
    assert change["heading"][1] == pytest.approx(-0.21)
    assert change["net"][1] == pytest.approx(-0.24)
    for key, reverse in radial_parts(b, a).items():
        np.testing.assert_allclose(change[key], -reverse)


def test_episode_first_paired_pool_and_sparse_strata():
    a = trajectory()
    b = trajectory(v=0.18)
    pair = [episode(10, "wall"), episode(10, "too_far")]
    x = comparison(a, b, pair)
    assert subset("new_far", x) and subset("contact->too_far", x)
    assert not subset("lost", x) and not subset("too_far->contact", x)
    b["active"][2:] = False
    b["live"][2:] = False
    b["applied"][:, 0] = 0.22
    b["odor"][:] = 1.0
    y = comparison(a, b, pair)
    report = pool([x, y])
    assert report["paired"]["far_lost"]["pairs"] == 1
    assert report["paired"]["far_detect"]["pairs"] == 0
    assert report["paired"]["far"]["bins"] == 102
    assert report["paired"]["all"]["a3"]["applied"] == pytest.approx(0.20)
    assert pool([])["n"] == 0


def test_separate_limiting_from_near_saturation():
    d = trajectory(5)
    d["applied"][:, 0] = [0.05, 0.10, 0.15, 0.2, 0.22]
    d["command"][0] = (0.025, 1.45)
    m, v = states(d)
    assert v["speed_saturated"].sum() == v["turn_saturated"].sum() == 1
    assert v["speed_limited"].sum() == 4 and m["far"].sum() == 5


def test_physical_envelope_reset_and_integrity_check():
    d = trajectory(5, v=0.25)
    d["valid"][2] = 0
    d["applied"][:, 0] = [0.05, 0.1, 0, 0.05, 0.1]
    trial = {k: v[None].astype(np.float32) if k != "live" else v[None] for k, v in d.items()}
    assert check_actions(trial).tolist() == [[True, True, False, True, True]]
    trial["applied"][0, 3, 0] = 0.20
    with pytest.raises(AssertionError):
        check_actions(trial)


def test_latency_threshold_two_bins_and_sign():
    trace = np.array(
        [[0.0, 0.0, -0.02, -0.02], [0.0, 1.0, 0.0, 0.0], [0.0009] * 4, [0.0, 0.001, 0.001, 0.0]]
    )
    x = latency(trace, 0.001)
    np.testing.assert_allclose(x, [0.15, np.nan, np.nan, 0.10], equal_nan=True)
    r = response(trace, 0.001, np.array([0.10, 0.05, 0.10, np.nan]))
    assert r["observed"] == 2 and r["negative_peak"] == 1
    assert r["median_s"] == pytest.approx(0.125)
    assert r["shared_onsets"] == 1 and r["median_from_input_s"] == pytest.approx(0.05)
    with pytest.raises(ValueError):
        latency(trace * np.nan, 0.001)


def test_brief_recovery_can_conceal_wrong_sign():
    arms = {f"intact_{k}": np.zeros((64, 2, 25, 2)) for k in ("brief", "reverse", "congruent")}
    for v in arms.values():
        v[:, 0, :, 1] = 0.2
        v[:, 1, :, 1] = -0.2
    arms["intact_brief"][0, 0, 6, 1] = -0.05
    r = cue_diagnostic(arms)
    assert r["brief_wrong_after"].sum() == 1 and r["brief_wrong_during"].sum() == 0
    arms["intact_reverse"][0, 1, 0, 1] = 0.0
    with pytest.raises(ValueError):
        cue_diagnostic(arms)


def test_directional_graph_counts_and_cycles():
    pre = np.array([0, 1, 2, 2, 4])
    post = np.array([1, 2, 1, 3, 3])
    assert distances(pre, post, 6, [0]).tolist() == [0, 1, 2, 3, -1, -1]
    assert distances(pre, post, 6, [0, 4]).tolist() == [0, 1, 2, 1, 0, -1]


def test_gate_checks_nested_scope_and_floats():
    check_gate({"cases": [("wind", 1.0)]}, {"cases": [["wind", 1.0 + 1e-12]]})
    with pytest.raises(AssertionError):
        check_gate([0.50], [0.51])
    with pytest.raises(ValueError):
        check_gate({"pass": True}, {"pass": 1})
    with pytest.raises(ValueError):
        check_gate({"pass": True}, {"eligible": True})


def test_visible_recovery_and_far_event_are_separate():
    from scripts.v3.phase_pairs import post_window, summarize_outside

    d = {k: v[None] for k, v in trajectory(1200).items()}
    d["after_d"] = np.ones((1, 1200))
    d["after_d"][0, 530:781] = 2.1
    row = dict(
        event_step=770, outcome="too_far", reacquisition_time_s=1.1, reacquisition_censored=False
    )
    stats = post_window(d, 0, row)
    assert stats["event"] == "after" and stats["regained"]
    assert stats["beyond_in_window"] == 230 and stats["beyond_after"] == 21
    assert summarize_outside([{"visible": stats}])["four_s"] == 1
    with pytest.raises(ValueError):
        post_window(d, 0, dict(row, event_step=769))


def test_aggregate_contacts_keep_censoring_and_reverse_outcomes_separate():
    from scripts.v3.phase_pairs import sensitivity

    data = [
        dict(sensitivity={"ap": dict(intact="target", turn_lag="too_far")}),
        dict(sensitivity={"ap": dict(intact="target", turn_lag="success")}),
    ]
    result = sensitivity(data, "ap")
    assert result["intact"] == {"target": 2}
    assert result["turn_lag"] == {"too_far": 1, "success": 1}


def test_open_loop_speed_comparison_uses_equal_inputs_and_same_rate_scale(monkeypatch):
    from contextlib import nullcontext

    import torch
    from flytrack_v3.circuit import STEER

    from scripts.v3 import phase_response

    ids = [b for both in STEER.values() for b in both]
    source = dict()
    weights = {
        "readout.rate_mean": torch.zeros(10),
        "readout.rate_scale": torch.ones(10),
        "readout.speed_weight": torch.tensor([1.0, -1.0]),
        "readout.speed_bias": torch.tensor(0.0),
    }
    for model in ("ap", "a3"):
        v = 0.0 if model == "ap" else 0.1
        z = np.zeros((7, 64, 60, 2, 2), dtype=float)
        z[..., 0] = -v
        dn = np.zeros((7, 64, 60, 2, 10))
        dn[..., ids.index(STEER["DNb05"][0])] = v
        result = {
            "command": np.full_like(z, 0.23 - v / 10),
            "dn": dn,
            "latent": z,
            "intact_hold": np.full((64, 2, 600, 2), 0.23 - v / 10),
        }
        source[model] = ({"report": {"stimulus": "same"}}, nullcontext(result))
    monkeypatch.setattr(phase_response, "sample", lambda root, m, block, i: source[m])
    q = phase_response.identical_speed(None, weights, ids)
    assert q["all"]["strong"]["speed"]["lower_count"] == 256
    assert q["wind"]["no_odor_8_30"]["speed"]["delta"] == pytest.approx(-0.01)
    assert q["all"]["inward_end"]["DNb05"]["delta"] == pytest.approx(-0.1)
    source["a3"][0]["report"]["stimulus"] = "different"
    with pytest.raises(ValueError):
        phase_response.identical_speed(None, weights, ids)
