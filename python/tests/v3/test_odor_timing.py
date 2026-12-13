"""Checks for paired A-only history experiments and censoring."""

import numpy as np
import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.world.teacher import OcclusionTeacher, PrivilegedTeacher
from flytrack_v3.chemistry import present

from scripts.v3.odor_timing import (
    CELLS,
    START,
    STOP,
    N,
    anchors,
    classify,
    compose,
    grid,
    odor_events,
)


def test_grid_paired_and_disjoint():
    seen = set()
    for seed in range(1, 6):
        for cell in range(len(CELLS)):
            ids, labels = grid(seed, cell)
            assert ids[:N] == ids[N:] and labels == ["occlusion"] * N + ["normal"] * N
            assert not seen.intersection(ids)
            assert not seen.intersection(grid(seed, cell, True)[0])
            seen.update(ids)
    assert len(seen) == 320


def test_natural_events_require_raw_valid_samples_and_no_reset():
    live = np.ones(STOP, bool)
    valid = live.copy()
    odor = np.zeros((STOP, 2))
    odor[START:205] = 0.45
    odor[205:210] = 0.001
    odor[210:, 0] = 0.0011
    assert odor_events(odor, valid, live) == dict(strong=180, loss=205, **{"return": 210})
    valid[203] = False
    assert odor_events(odor, valid, live) == dict(strong=180)
    live[207:] = False
    assert odor_events(odor, live, live) == dict(strong=180)
    assert not odor_events(odor * 0.2, live, live)


@pytest.mark.parametrize(
    "level",
    [
        np.nextafter(np.float32(0.001), np.float32(0)),
        np.float32(0.001),
        np.nextafter(np.float32(0.001), np.float32(1)),
        np.float64(0.001),
    ],
)
def test_raw_detection_and_telemetry_match_teacher_at_the_threshold(level):
    from scripts.v3.odor_report import telemetry

    odor = np.zeros((STOP, 2), dtype=level.dtype)
    odor[205:210, 0] = level
    valid = np.ones((STOP, 4), dtype=np.float32)
    valid[0, 2] = 0
    obs = dict(odor=torch.from_numpy(odor), valid=torch.from_numpy(valid))
    teacher = OcclusionTeacher(PrivilegedTeacher(SensorContractV2()))
    live = torch.ones(STOP, dtype=torch.bool)
    expected = teacher.cases(dict(occluded=live), obs) == 1
    assert torch.equal(expected, present(obs["odor"], obs["valid"][:, 2]))
    events = odor_events(odor, valid[:, 2] > 0, live.numpy())
    assert events == ({"return": 205, "loss": 210} if expected[205] else {})
    zero = np.zeros((1, STOP))
    action = np.zeros((1, STOP, 2))
    stats = telemetry(
        dict(
            odor=odor[None],
            valid=valid[None],
            d=zero,
            outward=zero,
            closing=zero,
            bearing=zero,
            command=action,
            applied=action,
        )
    )
    np.testing.assert_array_equal(stats["missing"][0], ~expected.numpy() & (valid[:, 2] > 0))


def test_terminal_event_distance_limit_is_strict_and_collision_takes_priority():
    row = dict(collision=False, success=False, steps=1200, within_distance_fraction=0.8)
    d = np.full(1200, 2.0)
    d[1:241] = 2.01
    assert classify(row, d) == ("other", None)
    d[402] = 3
    row["within_distance_fraction"] = 959 / 1200
    assert classify(row, d) == ("too_far", 402)
    row.update(collision=True, contact="wall", steps=503)
    assert classify(row, d) == ("wall", 502)
    row["contact"] = "none"
    with pytest.raises(ValueError):
        classify(row, d)


def test_control_reuse_and_truncation_are_explicit():
    data = dict(
        valid=np.ones((4, STOP, 4)), live=np.ones((4, STOP), bool), odor=np.zeros((4, STOP, 2))
    )
    rows = [
        dict(event_step=219, outcome="target"),
        dict(event_step=None, outcome="success"),
        dict(event_step=218, outcome="wall"),
        dict(event_step=760, outcome="wall"),
    ]
    spells = anchors(rows, data)
    assert [(x["kind"], x["row"], x["source"], x["t"]) for x in spells] == [
        ("end", 0, 0, 180),
        ("success_at_end", 1, 0, 180),
        ("visible_at_end", 2, 0, 180),
    ]
    data["live"][2, 219:] = False
    rows[1]["outcome"] = "other"
    assert [x["kind"] for x in anchors(rows, data)] == ["end"]


def test_success_reuse_counts_episodes_once_per_scenario_and_seed():
    from scripts.v3.odor_report import success_controls

    first = dict(
        seed=1,
        world="wind",
        motion="curved",
        scenario="occlusion",
        episode=123,
        kind="success_at_end",
    )
    windows = [
        *(dict(first, t=t) for t in (180, 190, 235)),
        dict(first, scenario="normal"),
        dict(first, seed=2),
        dict(first, kind="visible_at_end"),
        dict(first, kind="end"),
    ]
    assert success_controls(windows) == dict(windows=5, unique_episodes=3, max_uses=3)
    assert success_controls([]) == dict(windows=0, unique_episodes=0, max_uses=0)


def test_history_arms_are_independent_and_crossed():
    x = torch.tensor([[1], [2]])
    code, voltage = compose(x, -x, x * 10, -x * 10)
    assert code[:, 0].tolist() == [1, 2, 1, 2, -1, -2, -1, -2, 1, 2]
    assert voltage[:, 0].tolist() == [10, 20, -10, -20, 10, 20, -10, -20, 10, 20]
    assert torch.equal(x, torch.tensor([[1], [2]]))


def test_nonadditive_arms_and_predeclared_sign_floor():
    from scripts.v3.odor_report import decompose, reversal

    # Averaging both orders shares the interaction; the total must close exactly.
    a = np.array([[10, -1], [9, -2], [2, 1], [1, 4], [10, -1]], float)
    total, core, receptor = decompose(a)
    np.testing.assert_array_equal(total, [9, -5])
    np.testing.assert_array_equal(core, [1, -1])
    np.testing.assert_array_equal(receptor, [8, -4])
    assert reversal(-1e-5, 0.001, 1e-5) == "small"
    assert reversal(-1.1e-5, 0.001, 1e-5) == "reverse"
    assert reversal(-1.1e-5, 0.001, 0.001) == "small"


@pytest.mark.parametrize("controls", [(), (3901,), (3901, 3902, 3903)])
def test_censored_replay_does_not_invent_unobserved_steps_or_controls(controls):
    from scripts.v3.odor_report import window_record

    event = dict(row=0, t=180)
    live = np.arange(220)[None] < 200
    data = dict(live=live, command=np.zeros((1, 220, 2)), applied=np.zeros((1, 220, 2)))
    replay = dict(
        active=np.zeros((1, 20, 2, 2)),
        motion=np.zeros((1, 40, 5, 2)),
        limited=np.zeros((1, 40, 5, 2)),
    )
    for name in [
        "restore",
        "feedback/EPG",
        "passive",
        *(f"matched_feedback/EPG/{s}" for s in controls),
    ]:
        replay[name] = np.zeros((1, 40, 2))
    result = window_record(event, 0, data, replay)
    assert result["n"] == 20 and result["status"] == "censored" and "cmd_total_v40" not in result
    assert result["cmd_total_v20"] == 0
    assert {int(k.split("_")[1]) for k in result if k.startswith("matched_")} == set(controls)
    replay["motion"][0, 20, 1, 1] = 0.1
    with pytest.raises(ValueError, match="unmasked"):
        window_record(event, 0, data, replay)


def test_approach_decomposition_keeps_ego_motion_and_target_separate():
    from scripts.v3.odor_report import approach

    speed = np.r_[np.full(40, 0.2), np.full(20, 0.1)]
    cosine = np.r_[np.ones(40), np.full(20, 0.5)]
    target = np.r_[np.full(40, 0.2), np.zeros(20)]
    assert approach(speed, cosine, target) == pytest.approx(
        {"v_part": -0.075, "heading_part": -0.075, "target_part": 0.2}
    )


def test_signed_dn_change_retains_sigmoid_interaction():
    from scripts.v3.odor_report import motor_change

    terms = np.zeros((60, 2))
    terms[40:, 0] = -0.7
    terms[40:, 1] = 0.5
    change = motor_change(terms, 0.2)
    assert change["p09_change"] < 0 < change["b05_change"]
    assert sum(change.values()) == pytest.approx(0.25 - 0.5 / (1 + np.exp(-0.2)))
