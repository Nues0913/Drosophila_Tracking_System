"""Statistical and source-integrity checks for the isolated GRU comparison."""

import numpy as np
import pytest

from scripts.v3.gru_report import (
    INPUTS,
    action_summary,
    decode,
    paired,
    quantify,
    ridge,
    split,
    validate_row,
)


def test_split_is_disjoint_and_never_shuffles_across_motion():
    train, test, control = split(16)
    assert set(train) == set(control)
    assert not (set(train) & set(test))
    assert set(range(32)) == set(train) | set(test)
    assert (train // 16 == control // 16).all()
    assert (train != control).all()
    with pytest.raises(ValueError):
        split(3)


def test_bootstrap_uses_seeds_not_steps():
    r = quantify([1, 2, 3, 4, 5])
    assert r["mean"] == 3
    assert r["low"] == pytest.approx(1.8)
    assert r["high"] == pytest.approx(4.2)
    with pytest.raises(ValueError):
        quantify([0] * 320)


def test_paired_metrics_keep_early_losses_and_reject_reordered_rows():
    rows = [
        dict(
            train_seed=s,
            episode_seed=s,
            motion="wander",
            scenario="occlusion",
            variant="GRU2",
            success=True,
            contact="none",
            collision=False,
            live_at_onset=True,
            intervention_tracked=600,
            intervention_fraction=1.0,
            too_far=False,
        )
        for s in range(1, 6)
    ]
    struck = [
        dict(
            r,
            success=False,
            contact="target",
            collision=True,
            intervention_tracked=0,
            intervention_fraction=0.0,
            live_at_onset=False,
        )
        for r in rows
    ]
    result = paired(struck, rows)
    assert result["lost"] == 5
    assert result["paired_pp"]["collision"]["mean"] == 100
    assert result["paired_pp"]["intervention_fraction"]["mean"] == -100
    with pytest.raises(ValueError):
        paired(struck[::-1], rows)
    with pytest.raises(ValueError):
        paired(struck + struck, rows + rows)


def test_last_step_boundary_and_missing_window():
    r = dict(
        steps=1200,
        contact="none",
        collision=False,
        success=True,
        too_far=False,
        tracking_fraction=0.8,
        within_distance_fraction=0.8,
        intervention_tracked=480,
        intervention_fraction=0.8,
        window_live_steps=600,
        live_at_onset=True,
        onset_separation_m=0.01,
    )
    validate_row(r)
    for key, value in [
        ("onset_separation_m", 0.010001),
        ("tracking_fraction", 0.79),
        ("intervention_tracked", 481),
        ("contact", "wall"),
    ]:
        with pytest.raises(ValueError):
            validate_row({**r, key: value})
    validate_row(
        dict(
            r,
            steps=160,
            contact="both",
            collision=True,
            success=False,
            window_live_steps=0,
            live_at_onset=False,
            intervention_fraction=0.0,
            intervention_tracked=0,
            onset_separation_m=None,
        )
    )


def test_probe_uses_fitting_statistics_and_ignores_padded_samples():
    x = np.array([[0.0, 1.0], [2.0, 1.0]])
    query = np.array([[3.0, 2.0]])
    result = ridge(x, x[:, :1], query)
    assert result[0, 0] == pytest.approx(1 + 2 / 1.01)
    assert result[0, 0] == ridge(x, x[:, :1], np.vstack([query, query * 1000]))[0, 0]
    rng = np.random.default_rng(381)
    live = np.ones((32, 12), dtype=bool)
    live[::3, -4:] = False
    a = {k: rng.standard_normal((32, 12)) for k in ("d", "bearing", "closing", "outward")}
    a.update({k: rng.standard_normal((32, 12, 4)) for k in INPUTS})
    a["live"] = live
    a["gru"][:, :, 1] = a["d"]
    old = decode(a)
    assert old["scores"]["gru_matched"]["distance"] > 0.99
    assert old["scores"]["gru_shuffled"]["distance"] < 0.4
    for key in a:
        if key != "live":
            a[key][~live] = 1e6
    assert old == decode(a)


def test_probe_changes_only_training_labels_on_the_joint_live_mask(monkeypatch):
    train, test, shuffle = split(4)
    values = np.arange(8 * 6).reshape(8, 6)
    live = np.ones_like(values, dtype=bool)
    live[0, 2:] = False
    live[3, 3:] = False
    live[6, 4:] = False
    sample = {name: values[..., None] for name in INPUTS}
    sample.update({name: values for name in ("d", "bearing", "closing", "outward")})
    calls = []

    def probe(x, y, query):
        calls.append((x, y, query))
        return np.zeros((len(query), 4))

    monkeypatch.setattr("scripts.v3.gru_report.ridge", probe)
    result = decode(dict(sample, live=live), n=4)
    use = live[train] & live[shuffle]
    assert use.sum() < live[train].sum()
    assert result["fit_steps"] == result["control_steps"] == use.sum()
    assert result["held_steps"] == live[test].sum()
    assert len(calls) == 2 * len(INPUTS)
    for i, (x, y, query) in enumerate(calls):
        np.testing.assert_array_equal(x[:, 0], values[train][use])
        np.testing.assert_array_equal(y[:, 0], values[shuffle if i % 2 else train][use])
        np.testing.assert_array_equal(query[:, 0], values[test][live[test]])


def test_range_comparison_uses_live_aligned_pre_action_samples():
    actions = np.ones((1, 5, 2))
    a = dict(
        d=np.array([[0.65, 1.2, 1.21, 0.91, 0.93]]),
        bearing=np.array([[0, 0, 0, 2, 0]]),
        closing=np.array([[0.1, -0.1, 0, 0.2, 0]]),
        live=np.array([[1, 1, 1, 1, 0]], bool),
        one_action=actions,
        gru_action=actions,
        fly_action=actions,
    )
    r = action_summary(a)
    assert r["near_closing"]["steps"] == r["follow_opening"]["steps"] == 1
    assert r["far_all"]["steps"] == 1
    assert r["follow_all"]["steps"] == 1
    assert r["far_closing"] == {"steps": 0, "episodes": 0}


def test_history_shift_separates_baseline_and_timing():
    from scripts.v3.gru_report import history_shift

    one = np.ones((1, 3, 2))
    sample = dict(
        live=np.array([[True, True, False]]),
        one_action=one,
        gru_action=one + np.array([[[0.5, 1], [0.5, -1], [99, 99]]]),
    )
    measured = history_shift(sample)
    assert measured["steps"] == 2
    assert measured["speed"]["bias_fraction"] == 1.0
    assert measured["turn"]["bias_fraction"] == 0.0


def test_window_slope_removes_episode_offsets_and_excludes_unaligned_padding():
    from scripts.v3.gru_report import window_slopes

    d = np.array([[0.0, 1.0, 1.0, 2.0], [10.0, 11.0, 12.0, 12.0]])
    speed = np.array([[0.10, 0.25, 1e4, 1e4], [0.0, 0.15, 1e4, 1e4]])
    actions = np.stack([speed, np.zeros_like(speed)], -1)
    case = dict(
        d=d,
        live=np.array([[1, 1, 0, 1]] * 2, dtype=bool),
        bearing=np.array([[0.0, 0.0, 0.0, 2.0]] * 2),
        gru_action=actions,
        one_action=actions,
        fly_action=actions,
    )
    r = window_slopes(case)
    assert r["steps"] == 4
    assert r["slopes"]["gru_action"] == pytest.approx(0.15)
    assert window_slopes(dict(case, d=d * 0))["slopes"]["fly_action"] is None
