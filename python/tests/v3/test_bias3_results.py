"""Small endpoint fixtures keep transitions and time denominators independent of qualification."""

import numpy as np
import pytest

from scripts.v3.bias3_report import detail, kinematics, transition


def test_count_gained_lost_even_at_identical_pooled_success():
    before = [
        dict(
            seed=i,
            world="v1compat",
            motion=m,
            scenario="occlusion",
            outcome="success" if i < 32 else "target",
        )
        for i in range(64)
        for m in ("wander", "curved")
    ]
    after = [r.copy() for r in before]
    after[0]["outcome"] = "too_far"
    after[-1]["outcome"] = "success"
    result = transition(before, after[::-1], "v1compat")
    assert result["gained"] == result["lost"] == 1
    assert result["matrix"]["success"]["too_far"] == result["matrix"]["target"]["success"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        transition(before, [*after[:-1], after[0]], "v1compat")


def test_chase_and_near_only_count_live_occlusion_decisions():
    rows = [dict(scenario="occlusion", steps=164, collision=False, outcome="too_far")]
    n = (1, 1200)
    t = dict(
        d=np.full(n, 1.1),
        bearing=np.zeros(n),
        live=np.arange(1200)[None, :] < 164,
        tracked=np.zeros(n, bool),
        outward=np.full(n, 0.2),
        applied=np.full((*n, 2), 0.22),
        command=np.full((*n, 2), 0.25),
    )
    t["d"][0, 161] = 0.6
    t["bearing"][0, 163] = np.pi / 3
    detail(rows, t)
    chase = kinematics(rows, "chase")
    assert chase["steps"] == 2 and chase["closing"] == pytest.approx(0.02)
    assert chase["gaining"] == 1 and chase["applied"] == pytest.approx(0.22)
    assert kinematics(rows, "near")["steps"] == 1
    assert kinematics([], "near")["applied"] is None
