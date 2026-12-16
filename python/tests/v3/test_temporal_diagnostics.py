"""Timing, split and intervention invariants independent of private checkpoints."""

import numpy as np
import pytest
import torch

from scripts.v3.temporal_data import unpack
from scripts.v3.temporal_events import describe, is_case, series
from scripts.v3.temporal_memory import erase, mirror, quantify, verify
from scripts.v3.temporal_probe import (
    aggregate,
    assess,
    fit_score,
    observations,
    ordered,
    orderless,
    shuffled,
    target,
    weights,
)
from scripts.v3.temporal_rollout import check_records, masked


def deviation(*, exit_at=10, back=None, far=120, n=600):
    t = np.arange(600)
    angle = np.where((t >= exit_at) & (t < (back if back is not None else 600)), 1.0, np.pi / 4)
    return dict(
        live=t < n,
        d=np.where(t >= far, 2.01, 2.0),
        bearing=angle,
        command=np.ones((600, 2)),
        applied=np.ones((600, 2)),
        closing=t * 0.0,
        odor=np.zeros((600, 2)),
        valid=np.ones((600, 4)),
    )


def test_first_exit_and_four_second_deadline_are_on_different_clocks():
    tracked = np.ones(1200, bool)
    x = describe(deviation(back=85), tracked, "success")
    assert x["first"]["confirm"] == 14 and x["first"]["back"] == 89
    assert x["base"]["recovery_s"] == 4.0 and x["in4_before"]
    y = describe(deviation(back=86), tracked, "success")
    assert y["first"]["before"] and not y["in4_before"]
    assert y["base"]["status"] == "unrecovered"
    assert not is_case(y)


def test_onset_is_not_available_until_confirmation_and_ties_do_not_count():
    tracked = np.ones(1200, bool)
    assert describe(deviation(far=14), tracked, "too_far")["clock"] == "range_by_confirmation"
    assert describe(deviation(back=61, far=65), tracked, "too_far")["clock"] == "tie"
    assert describe(deviation(back=60, far=65), tracked, "too_far")["in4_before"]
    assert not is_case(describe(deviation(far=33), tracked, "too_far"))
    assert is_case(describe(deviation(far=34), tracked, "too_far"))
    assert not is_case(describe(deviation(far=34), tracked, "target"))
    assert describe(deviation(n=15), tracked, "wall")["base"]["status"] == "censored"


def test_impossible_rescue_and_reentry_are_accounted_for():
    t = np.ones(1200, bool)
    t[:240] = False
    d = deviation(exit_at=76, far=210)
    # The action at 160+80 is still in the future at this decision.
    t[240] = False
    assert is_case(describe(d, t, "too_far"))
    t[239] = True
    t[241] = False
    assert not is_case(describe(deviation(exit_at=80, far=210), t, "too_far"))
    d = deviation(back=20)
    d["bearing"][55:] = 1
    a = describe(d, np.ones(1200, bool), "too_far")
    assert not is_case(a) and a["best_lead"] == 120 - 59
    assert series(np.tile([True, True, True, True, False], 10)) == []


def test_both_signs_have_equal_mass_and_ep_duplication_has_no_influence():
    ep = np.array([1, 1, 1, 1, 2, 2])
    sign = np.array([1, 1, 1, -1, 1, -1])
    w = weights(sign, ep)
    np.testing.assert_allclose(w, [1 / 12] * 3 + [0.25] * 3)
    x = np.array([[2, 2, 2, 0, 1, 0]]).T.astype(float)
    a = fit_score(x, sign, w, x)
    idx = np.r_[0, 1, 2, 0, 1, 2, 3, 4, 5]
    b = fit_score(x[idx], sign[idx], weights(sign[idx], ep[idx]), x)
    np.testing.assert_allclose(a, b)
    v, m = aggregate(x, sign, ep)
    assert m.sum() == 4 and v[0, 1, 0] == 2
    with pytest.raises(ValueError):
        weights(np.ones(6), ep)


def test_history_order_control_keeps_channels_and_endpoint():
    x = np.random.default_rng(1).normal(size=(20, 40, 8))
    y = shuffled(x, 123)
    assert np.array_equal(y[:, -1], x[:, -1])
    np.testing.assert_allclose(orderless(x), orderless(y), atol=1e-12)
    assert not np.allclose(ordered(x), ordered(y))
    for i in range(len(x)):
        assert set(map(tuple, x[i])) == set(map(tuple, y[i]))
    raw = np.array([[1e-3, 0.0], [3.0, 1.0], [1.0, 2.0]])
    code = np.ones((3, 10))
    code[1, 8] = 0
    code[2, 9] = 0
    z = observations(raw, code)
    assert not z[0, -1] and not z[1, :2].any() and not z[2, 2:4].any()


def test_radial_sign_and_range_sign_are_distinct_and_rare_support_is_reported():
    a = dict(
        movement=np.array([[1, 1, 0.3, 0.01], [1, -1, -0.1, 0.1], [1, 0.2, 0.0, 0.1]]),
        ep=np.arange(3),
        action=np.ones((3, 2)),
    )
    keep, y = target(a, "gap")
    assert keep.tolist() == [True, True, False] and y[0] == -1
    keep, y = target(a, "outward")
    assert keep.tolist() == [False, True, True] and y[1] == 1
    assert not assess(a, a, {}, {}, "outward")["qualified"]


def test_cue_mirror_is_reversible_and_never_edits_eyes_or_flags():
    x = torch.arange(2 * 3 * 298).reshape(2, 3, 298)
    y = mirror(x, "both")
    assert torch.equal(mirror(y, "both"), x)
    assert torch.equal(x[..., :288], y[..., :288]) and torch.equal(x[..., 294:], y[..., 294:])
    assert torch.equal(y[..., 288:290], x[..., 290:292])
    assert torch.equal(y[..., 292], x[..., 293])
    assert torch.equal(mirror(mirror(x, "wind"), "odor"), y)
    with pytest.raises(ValueError):
        mirror(x[..., :60], "odor")


def test_state_equalization_leaves_other_cells_and_original_unchanged():
    x = torch.arange(4 * 5).reshape(4, 5).float()
    original = x.clone()
    y = erase(x, np.array([2, 4]))
    assert torch.equal(y[:2, 2::2], y[2:, 2::2])
    assert torch.equal(y[:, :2], x[:, :2]) and torch.equal(x, original)
    assert torch.equal(y[:2] + y[2:], x[:2] + x[2:])
    assert verify(y.numpy(), y.numpy()) == 0
    with pytest.raises(ValueError):
        verify(x.numpy(), y.numpy())


def test_minimum_matched_causal_criteria_fail_closed():
    sham = np.zeros((81, 8, 2))
    sham[:, :4, 1] = 0.2
    raw = {"sham": sham, "state/A": sham * 0.3}
    raw.update({f"matched_state/A/{i}": sham * 0.95 for i in (3901, 3902)})
    assert not quantify(raw, slice(None))["state/A"]["selected"]
    raw["matched_state/A/3903"] = sham * 0.9
    assert quantify(raw, slice(None))["state/A"]["selected"]
    assert not quantify({k: v * 0.01 for k, v in raw.items()}, slice(None))["state/A"]["selected"]
    raw["matched_state/A/3903"] = sham * 0.2
    assert not quantify(raw, slice(None))["state/A"]["selected"]


def test_temporal_chunking_and_terminal_mask():
    x = torch.arange(24).reshape(6, 4)
    stacked = x.view(3, 2, 4).transpose(1, 2).flatten(0, 1)
    assert torch.equal(unpack(stacked, 4), x)
    assert masked(x[0], torch.tensor([True, True, False, False])).tolist() == [0, 1, 0, 0]
    t = torch.arange(1200)[:, None]
    d = dict(
        live=t < 1200,
        end=t == 1199,
        tracked=t < 960,
        near=t < 1200,
        contact=t < 0,
        occluded=(t >= 160) & (t < 760),
        terminal_success=t == 1199,
        sensor=torch.zeros(1200, 1, 10),
    )
    check_records(d, ["occlusion"])
    d["tracked"][1] = False
    with pytest.raises(ValueError):
        check_records(d, ["occlusion"])
