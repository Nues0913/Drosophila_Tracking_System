"""Small, GPU-independent checks of the two time conventions and paired scene accounting."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.v3 import step2_report as report
from scripts.v3.phase_pairs import escapes


def record(far, hit, contact="none"):
    return dict(
        collision=contact != "none",
        contact=contact,
        steps=1200,
        tracking_fraction=hit / 1200,
        within_distance_fraction=(1200 - far) / 1200,
        success=hit >= 960 and contact == "none",
    )


def test_boundary_and_contact_use_the_official_row():
    assert report.label(record(240, 960)) == "success"
    assert report.label(record(240, 959)) == "other_miss"
    assert report.label(record(241, 959)) == "too_far"
    for cause in ("target", "wall", "both"):
        assert report.label(record(400, 800, cause)) == cause
    with pytest.raises(ValueError):
        report.label(record(401, 799, "unrecorded"))


def test_decision_window_is_not_the_original_post_physics_metric():
    row = dict(
        steps=760,
        scenario="occlusion",
        contact="wall",
        collision=True,
        tracking_fraction=2 / 760,
        fixed_window_tracking=1 / 600,
    )
    n = (1, 1200)
    live = np.arange(1200)[None, :] < 760
    hit = np.zeros(n, dtype=bool)
    hit[0, [report.START - 1, report.START]] = True
    final = np.arange(1200)[None, :] == 759
    t = dict(
        x=np.zeros((*n, 10)),
        odor=np.zeros((*n, 2)),
        live=live,
        end=final,
        collision=final,
        contact=final.astype(int) * next(k for k in range(4) if report.CONTACTS[k] == "wall"),
        tracked=hit,
    )
    with pytest.raises(ValueError, match="recorder times"):
        report.check_trace([row], t)
    row["fixed_window_tracking"] = 2 / 600
    report.check_trace([row], t)
    assert hit[:, 160:760].sum() == 1
    hit[0, 760] = True
    with pytest.raises(ValueError, match="resurrected"):
        report.check_trace([row], t)


def event(n, good=None):
    b = np.full(n, 1.5)
    if good is not None:
        b[good:] = 0
    return escapes(dict(live=np.ones(n, dtype=bool), bearing=b, d=np.ones(n)))


def test_five_step_recovery_and_censoring_remain_distinct():
    events = [event(80, 75), event(90, 76), event(79), event(7, 0)]
    out = report.angle_summary(events)
    assert out["returned"] == 1 and out["observed"] == 2 and out["censored"] == 1
    assert out["deviated"] == 3 and out["recovery_mean_s"] == 4
    assert out["order"] == {"turn_only": 3, "neither": 1}
    assert out["both_observed"] == 0 and out["median_heading_lead_s"] is None
    one = event(12)
    both = report.angle_summary([one, dict(one, range_bin=5)])
    assert both["order"] == dict(turn_only=1, turn_first=1)
    assert both["both_observed"] == 1 and both["median_heading_lead_s"] == 0.25
    observed = dict(steps=1200, regained_s=4.0, reacquisition_censored=False)
    short = dict(steps=758, regained_s=None, reacquisition_censored=None)
    right = dict(steps=1200, regained_s=None, reacquisition_censored=True)
    assert report.visible_summary([observed, short, right]) == dict(
        n=3,
        eligible=2,
        ended_at_boundary=0,
        aligned_at_boundary=0,
        observed=1,
        censored=1,
        missing=1,
        regained4=1,
        mean_s=4.0,
    )


def example():
    return [
        dict(
            world=w,
            motion=m,
            scenario="occlusion",
            seed=j,
            collision=False,
            outcome="success",
            tracking_1200=1.0,
            tracking_600=1.0,
            event=event(5, 0),
        )
        for w in ("wind", "v1compat")
        for m in ("curved", "wander")
        for j in range(report.N)
    ]


def test_paired_scenes_survive_order_and_preserve_both_transfer_directions(monkeypatch):
    monkeypatch.setattr(report, "REPS", 200)
    x = example()
    y = deepcopy(x)
    for j in (0, 128):
        x[j]["outcome"] = "too_far"
        y[j + 1]["outcome"] = "too_far"
        y[j + 3]["outcome"] = "target"
        y[j + 3]["collision"] = True
    y.reverse()
    plan = report.plan_resampling()
    data = report.intervals(x, y, plan)
    assert data["wind"] == data["v1compat"]
    d = data["wind"]
    assert d["occlusion"]["collision"]["delta_pp"] == 100 / 128
    assert d["occlusion"]["success"]["delta_pp"] == -100 / 128
    assert d["too_far_transfers"]["new"]["n"] == d["too_far_transfers"]["rescued"]["n"] == 1
    assert d["transitions"]["success->too_far"] == 1
    with pytest.raises(ValueError, match="pairing failure"):
        report.intervals(x, y[:-1], plan)
    with pytest.raises(ValueError, match="duplicate scene"):
        report.intervals(x, [*y, y[0]], plan)
    y[0]["seed"] = x[-1]["seed"] = 9988
    with pytest.raises(ValueError, match="unmatched scene"):
        report.intervals(x, y, plan)


def test_paired_summary_preserves_collision_lost_tail():
    observations = [
        dict(
            outcome="both",
            collision=True,
            tracking_live=1.0,
            tracking_1200=0.5,
            tracking_600=0.0,
            recorder_600=1 / 600,
        ),
        dict(
            outcome="too_far",
            collision=False,
            tracking_live=0.5,
            tracking_1200=0.5,
            tracking_600=0.5,
            recorder_600=0.5,
        ),
    ]
    r = report.episode_summary(observations)
    assert r["tracking_1200"] == 0.5 and r["tracking_live"] == 0.75 and r["tracking_600"] == 0.25
    assert r["collision"] == r["both"] == 1 and r["too_far"] == 1
    with pytest.raises(ValueError, match="outcome mismatch"):
        report.episode_summary([dict(observations[0], collision=False)])


def test_critic_and_rest_deltas_do_not_hide_actor_or_rng_drift():
    import torch

    from scripts.v3.step2_verify import deltas

    a = {
        k: torch.zeros(5)
        for k in ("critic", "update_rng", "sample_rng", "mix_rng", "weights", "rest")
    }
    b = {**a, "critic": torch.ones(5), "rest": torch.full((5,), 1e-8)}
    measured = deltas(a, b)
    assert measured["critic"]["mae"] == 1 and measured["rest"]["changed"] == 5
    for key in ("weights", "mix_rng", "sample_rng", "update_rng"):
        with pytest.raises(ValueError, match="different actors"):
            deltas(a, {**b, key: torch.ones(5)})


def test_treatment_counts_replays_once_per_optimizer_exposure():
    from scripts.v3.step2_verify import treatment

    neutral = [dict(update=i + 1) for i in range(20)]
    active = dict(
        step2_batches=15.0,
        step2_puff=0.0,
        step2_wind=15.0,
        step2_samples=43.0,
        step2_loss=0.12,
        epochs_run=2.0,
    )
    tail = dict(active, step2_loss=0.06, epochs_run=4.0)
    result = treatment([*neutral, active, tail], "turn")
    assert result["optimizer_steps"] == 48 and result["batches"] == 30 and result["samples"] == 86
    assert result["mean_loss"] == pytest.approx(0.08)
    assert treatment(neutral, "turn") is None
    with pytest.raises(ValueError, match="before"):
        treatment([*neutral, active], "a3")
    with pytest.raises(ValueError, match="missing"):
        treatment([*neutral, {}, active], "gap")


def test_two_rollback_origins_must_restore_the_same_visible_and_occluded_actor():
    from scripts.v3.step2_verify import audit_replay

    row = dict(steps=100, nll=-0.4)
    strata = {
        k: dict(before=row, after=row, rescued=row, restoration_error=0)
        for k in ("occluded", "visible")
    }
    x = dict(
        before=-0.2,
        after=-0.4,
        rescued=-0.4,
        burn=16,
        sequences=16,
        sequence_indices=list(range(16)),
        restoration_error=0,
        strata=strata,
    )
    assert audit_replay(dict(replay=x, stage1_replay=x))["replay"] == x
    bad = dict(x, sequence_indices=list(range(1, 17)))
    with pytest.raises(ValueError, match="different probes"):
        audit_replay(dict(replay=x, stage1_replay=bad))
    wrong = deepcopy(x)
    wrong["strata"]["occluded"]["rescued"] = {"steps": 9}
    with pytest.raises(ValueError, match="stratified"):
        audit_replay(dict(replay=wrong, stage1_replay=x))


def test_post_physics_alignment_at_exactly_38_seconds_keeps_terminal_episode_in_denominator():
    row = dict(steps=760, regained_s=0.0, reacquisition_censored=False)
    x = report.visible_summary([row])
    assert (
        x["eligible"] == x["regained4"] == x["ended_at_boundary"] == x["aligned_at_boundary"] == 1
    )
    earlier = dict(row, regained_s=None, reacquisition_censored=None)
    assert report.visible_summary([earlier])["eligible"] == 0
    with pytest.raises(ValueError, match="sentinel"):
        report.visible_summary([dict(row, reacquisition_censored=True)])
