"""Independent checks for whole-episode counts, paired outcomes and response bounds."""

from fractions import Fraction

import numpy as np
import pytest

from scripts.v3 import direct_certificate as cert
from scripts.v3.direct_recheck import CASES, MOTIONS, WORLDS, recount
from scripts.v3.prior_speed import V, panel


def grid(hidden, collisions, normal, noise, contacts):
    rows = {}
    for i, world in enumerate(WORLDS):
        for j, motion in enumerate(MOTIONS):
            for case in CASES:
                if case == "occlusion":
                    s, c = hidden[j], collisions[j]
                elif case in {"noise", "normal"}:
                    n = normal[i] if case == "normal" else noise[i]
                    s, c = (n // 2 + (j < n % 2)), 0
                else:
                    s, c = 0, contacts if (i, j) == (0, 0) else 0
                assert 0 <= s <= s + c <= 64
                for k in range(64):
                    hit = k >= 64 - c
                    rows[world, motion, case, k] = (k < s, hit, "wall" if hit else "none")
    return rows


def candidate(**changes):
    settings = dict(
        hidden=(19, 16), collisions=(25, 16), normal=(121, 123), noise=(109, 122), contacts=37
    )
    return grid(**(settings | changes))


def control(**changes):
    settings = dict(
        hidden=(12, 10), collisions=(33, 28), normal=(123, 125), noise=(111, 124), contacts=22
    )
    return grid(**(settings | changes))


def test_fixed_counts_and_integer_retention_are_both_binding():
    checks, keep = recount(control(), candidate())
    assert len(checks) == 6 and len(keep) == 5 and all(checks.values()) and all(keep.values())
    checks, keep = recount(control(), candidate(normal=(120, 123), noise=(109, 121)))
    assert all(checks.values()) and not keep["wind/normal"] and not keep["v1compat/noise"]
    checks, keep = recount(control(), candidate(contacts=38))
    assert not checks["pooled_non_occluded_contacts"] and not keep["pooled_contacts"]
    checks, _ = recount(control(), candidate(normal=(119, 123)))
    assert not checks["pooled_normal"]


def test_new_reference_cannot_shift_the_absolute_gates_down():
    a = control(hidden=(11, 9), collisions=(34, 29), normal=(122, 124), contacts=24)
    checks, _ = recount(
        a, candidate(hidden=(11, 23), collisions=(3, 39), normal=(119, 123), contacts=38)
    )
    assert not any(checks.values())
    checks, _ = recount(control(hidden=(17, 14), collisions=(18, 18)), candidate())
    assert not checks["success_gain"] and not checks["collision_reduction"] and not checks["curved"]


def test_no_per_episode_choice_in_the_blind_expectation_bound():
    rows = []
    for pick in ("v20", "v22", "v18", "intact", "intact", "none"):
        rows.append({name: "success" if name == pick else "other" for name in V})
    out = panel(rows)
    assert out["oracle"] == 5 and out["blind"] == 2
    assert out["events"]["v20"]["gained"] == 1 and out["events"]["v20"]["lost"] == 2
    assert out["events"]["v20"]["paired_p_unadjusted"] == 1.0
    assert out["events"]["intact"]["paired_p_unadjusted"] == 1.0


def test_certificate_residual_is_bounded_as_a_rational():
    a = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0], [1.0, 1.0]])
    b = np.array([2.5, 2.5, 2.5, 2.5, 1.0])
    c = np.array([1.0, 1.0])
    lo, hi = cert.certify(c, a, b, [0.5, 0.5], [(4, 1.0)])
    assert lo == hi == 1
    lo, hi = cert.certify(c, a, b, [0.5, 0.5], [(4, 0.875)])
    assert hi == Fraction(3, 2) and lo == 1
    # In binary64 the sum rounds down to 1, despite a strictly positive excess.
    assert 1 + 2.0 ** (-55) == 1.0
    with pytest.raises(ValueError, match="infeasible"):
        cert.certify(c, a, b, [1.0, 2.0 ** (-55)], [(4, 1.0)])
    with pytest.raises(ValueError, match="dual weights"):
        cert.certify(c, a, b, [0, 0], [(4, -1.0)])
    with pytest.raises(ValueError, match="coordinate bound"):
        cert.certify(c, a[1:], b[1:], [0, 0], [])


def test_bootstrap_keeps_motion_pairs_and_offset_strata(monkeypatch):
    from scripts.v3 import direct_tables as tables

    monkeypatch.setattr(tables, "B", 1200)
    v = np.zeros((2, 64, 2, len(tables.FIELDS)))
    v[:, :, 0, 0] = 1.0
    v[:, :, 1, 0] = -1.0
    v[0, :, :, 1] = 1.0
    v[1, :, :, 1] = -1.0
    v[:, :, :, 2] = 0.25
    result = tables.bootstrap(v, 1729)
    for name, expected in (("success", 0.0), ("collision", 0.0), ("too_far", 25.0)):
        assert result[name] == {"pp": expected, "lo": expected, "hi": expected}
    with pytest.raises(ValueError, match="pairing"):
        tables.bootstrap(v[:, :, :1], 1729)
    v[1, 3, 0, 1] = np.nan
    with pytest.raises(ValueError, match="pairing"):
        tables.bootstrap(v, 1729)


def test_chart_reports_strictest_reference_and_retention():
    from scripts.v3.direct_chart import gates

    ref = dict(
        wind=[22, 61],
        curved=[12, 33],
        wander=[10, 28],
        normal=248,
        contacts=22,
        visible=[123, 125, 111, 124],
    )
    student = dict(
        wind=[35, 41],
        curved=[18, 21],
        wander=[17, 20],
        normal=244,
        contacts=37,
        visible=[121, 123, 109, 122],
    )
    limits, checks, retention = gates([ref, ref, student])
    assert limits["wind"] == [35, 41] and all(checks.values()) and all(retention.values())
    new = dict(ref, wind=[23, 60], contacts=21, normal=249, visible=[123, 126, 111, 124])
    limits, checks, retention = gates([new, ref, student])
    assert limits["wind"] == [36, 40] and not checks["collision_reduction"]
    assert (
        not checks["success_gain"]
        and not retention["pooled_contacts"]
        and not retention["v1compat/normal"]
    )
