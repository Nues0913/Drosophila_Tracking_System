"""Exhaustive small count problems, independent of the three endpoint results."""

from itertools import combinations, product

import pytest

from scripts.v3.joint_deficit import TICKS, changes, margin


def labels(n):
    # Assign each distinct episode to success, collision or other failure.
    for s in range(n + 1):
        for c in range(n - s + 1):
            yield s, c


def test_joint_bound_is_sharp_in_count_relaxation():
    # Enumerate every pair of groups of two episodes each, every threshold
    # and every number of changes, always choosing hits first in each group.
    for (u, a), (v, b) in product(labels(2), repeat=2):
        choices = sorted(
            (i + j, u + i, v + j, max(0, a - i), max(0, b - j))
            for i in range(3 - u)
            for j in range(3 - v)
        )
        for g, h, p, q in product(range(3), repeat=4):
            for total, cap in product(range(5), repeat=2):
                expected = next(
                    n
                    for n, s, t, c, d in choices
                    if s >= g and t >= h and c <= p and d <= q and s + t >= total and c + d <= cap
                )
                assert changes((u, v), (a, b), (g, h), (p, q), total, cap) == expected


def test_motion_floor_and_contact_budget_require_distinct_episodes():
    # One extra win in curved, one fewer collision in wander. No overlap.
    assert changes((11, 24), (0, 28), (12, 10), (33, 28), 35, 27) == 2
    assert changes((11, 24), (1, 27), (12, 10), (33, 28), 35, 27) == 1
    assert changes((16, 12), (24, 15), (12, 10), (33, 28), 35, 41) == 7


def test_margin_lower_bounds_match_subset_search():
    # (motion, required additional tracked frames, collided)
    rows = [(0, 20, 0), (0, 81, 0), (0, 0, 1), (1, 5, 0), (1, 40, 0), (1, 0, 1)]
    for a, b, total in product(range(5), range(5), range(8)):
        sets = [
            group
            for k in range(len(rows) + 1)
            for group in combinations(rows, k)
            if len(group) >= total
            and sum(x[0] == 0 for x in group) >= a
            and sum(x[0] == 1 for x in group) >= b
        ]
        got = margin([[20, 81], [5, 40]], (0, 0), (1, 1), (a, b), total)
        for x in TICKS:
            options = [
                sum(r[2] for r in subset) for subset in sets if all(r[1] <= x for r in subset)
            ]
            assert got["min_contact_to_success"][str(x)] == min(options, default=None)
        fixed = [[r[1] for r in subset] for subset in sets if not any(r[2] for r in subset)]
        costs = got["fixed_contacts_success_only"]
        if fixed:
            assert costs["extra_tracked_steps"] == min(map(sum, fixed))
            assert costs["max_extra_tracked_steps"] == min(max(g, default=0) for g in fixed)
        else:
            assert costs is None


@pytest.mark.parametrize("values", [[0], [-2], [1, 961], [9, 1]])
def test_reject_bad_margin(values):
    with pytest.raises(ValueError, match="tracking margin"):
        margin([values, []], (2, 1), (1, 1), (1, 2), 3)


def test_closed_success_motion_thresholds_and_contact_timing():
    from scripts.v3.joint_deficit import MOTIONS, assess

    rows = []
    curves = {}
    for world, case, movement in product(
        ("wind", "v1compat"), ("normal", "occlusion", "noise", "conflict"), MOTIONS
    ):
        for seed in range(64):
            focal = world == "wind" and case == "occlusion"
            c = focal and 17 <= seed < 38
            # Normal can lose only 13. All 14 losses here are collisions.
            visible = case == "normal" and world == "wind" and movement == "curved" and seed < 14
            # 25 further non-occluded hits in noise bring the total to 39.
            visible |= case == "noise" and world == "wind" and movement == "wander" and seed < 25
            win = seed < 17 if focal else not visible
            collision = c or visible
            rows.append(
                dict(
                    seed=seed,
                    world=world,
                    scenario=case,
                    motion=movement,
                    steps=760 if collision else 1200,
                    collision=collision,
                    tracking_1200=(759 if collision else (960 if win else 940)) / 1200,
                    outcome="target" if collision else ("success" if win else "other_miss"),
                )
            )
        if world == "wind" and case == "occlusion":
            curves[movement] = {"exact": {"upper": [64] * 760 + [43] * 421 + [17] * 20}}
    result = assess(rows, curves)
    assert result["min_changed_outcomes"] == 3
    assert result["min_nonoccluded_changes"] == 2
    assert result["min_wind_occlusion_changes"] == 1
    assert result["wind_changes_before_vision"] == 1
    assert result["wind_last_decisions"] == [759]
    assert result["min_contact_to_success"]["20"] == 0
    assert result["min_contact_to_success"]["10"] == 1
    assert not result["wind_contact_identities_can_stay"]
    assert result["fixed_contacts_success_only"]["extra_tracked_steps"] == 20
    with pytest.raises(ValueError, match="development grid"):
        assess(rows + rows[:1], curves)
    curve = curves["curved"]["exact"]["upper"]
    # The t=759 case passes separate cumulative lower and upper checks
    # but leaves only 20 slots for 21 unavoidable losses at t=760.
    for t, end, wrong in ((1181, 1182, 43), (240, 760, 63), (759, 760, 63)):
        old = curve[t:end]
        curve[t:end] = [wrong] * (end - t)
        with pytest.raises(ValueError, match="impossible loss timing"):
            assess(rows, curves)
        curve[t:end] = old
    collision = next(r for r in rows if r["scenario"] == "occlusion" and r["collision"])
    collision["tracking_1200"] = 0.0
    with pytest.raises(ValueError, match="impossible loss timing"):
        assess(rows, curves)
    collision["tracking_1200"] = 759 / 1200
    rows[-1]["tracking_1200"] = 0.0
    with pytest.raises(ValueError, match="bad episode"):
        assess(rows, curves)
