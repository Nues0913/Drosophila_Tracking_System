"""Proof obligations for the historical prefix bound, independent of any trained policy."""

import io
import itertools
import zipfile

import numpy as np
import pytest

from scripts.v3.occlusion_bound import (
    ENTRY,
    STEPS,
    check_trace,
    checked_zip,
    entry_by_outcome,
    episode,
    first_block,
    members,
    oracle,
    prefix_curve,
    sha,
    verified,
)


def timeline(hits, contact):
    q, cause = first_block(hits, contact)
    return dict(
        q=q,
        cause=cause,
        outcome="target" if contact else "success" if hits.sum() >= 960 else "too_far",
        contact=len(hits) - 1 if contact else STEPS,
    )


@pytest.mark.parametrize(
    ("n", "misses", "contact", "expected"),
    (
        (1200, 240, False, (1200, "success")),
        (1200, 241, False, (240, "miss")),
        (1200, 0, True, (1199, "contact")),
        (1, 0, True, (0, "contact")),
        (241, 241, True, (240, "contact")),
        (242, 241, True, (240, "miss")),
    ),
)
def test_first_irreversible_step_includes_cumulative_misses_and_contact_tie(
    n, misses, contact, expected
):
    assert first_block(np.arange(n) >= misses, contact) == expected


def test_change_at_first_block_still_allowed_and_prefix_matches_exhaustive_count():
    # Noncontiguous missed steps. Only decisions still to come may change.
    alternating = np.arange(STEPS) % 2 == 1
    samples = [
        (np.ones(STEPS, dtype=bool), False),
        (alternating, False),
        (alternating[:950], True),  # subsequent contact must not count twice
        (np.ones(760, dtype=bool), True),
    ]
    rows = [timeline(*sample) for sample in samples]
    counts = prefix_curve(rows, 2)
    for t in range(STEPS + 1):
        possible = sum(
            (not collision or len(hit) > t) and hit[:t].sum() + STEPS - t >= 960
            for hit, collision in samples
        )
        assert counts["upper"][t] == possible
        assert counts["first_contact"][t] + counts["first_miss_241"][t] == 4 - possible
    assert counts["last_prefix_meeting_count"] == 759
    assert counts["upper"][759:761] == [2, 1]
    assert counts["observed_success"] == counts["upper"][-1] == 1
    assert counts["cuts"]["1200"]["first_contact"] == 1
    assert counts["cuts"]["1200"]["contacts_any_order"] == 2
    assert prefix_curve(rows, 1)["last_prefix_meeting_count"] == STEPS


def test_prefix_bound_is_necessary_for_every_possible_suffix():
    # Enumerate all possible continuations over the last four ticks.
    for miss_count, prefix_contact in itertools.product((239, 240, 241), (False, True)):
        prefix = np.arange(STEPS - 4) >= miss_count
        candidate = timeline(
            prefix if prefix_contact else np.r_[prefix, np.zeros(4, bool)], prefix_contact
        )
        possible = int(candidate["q"] >= len(prefix))
        completions = [
            not prefix_contact and not contact and (prefix.sum() + sum(suffix) >= 960)
            for suffix in itertools.product((False, True), repeat=4)
            for contact in (True, False)
        ]
        assert int(any(completions)) == possible


@pytest.mark.parametrize(
    "values", (np.empty(0, bool), np.ones(1199, bool), np.ones(STEPS), np.ones((STEPS, 1), bool))
)
def test_disallow_truncated_survivors_and_wrong_shape(values):
    with pytest.raises(ValueError, match="invalid first-episode"):
        first_block(values, False)


def panel(n=STEPS):
    ticks = np.arange(1, STEPS + 1)[None]
    contact = (ticks == n) & (n < STEPS)
    return dict(
        live=ticks <= n,
        tracked=ticks <= n,
        end=ticks == n,
        collision=contact,
        contact=contact.astype(np.int32),
        d=np.ones_like(ticks),
        bearing=np.zeros_like(ticks),
        valid=np.ones((1, STEPS, 4)),
        applied=np.zeros((1, STEPS, 2)),
        odor=np.zeros((1, STEPS, 2)),
    )


@pytest.mark.parametrize("invalid", ("live", "end", "collision", "contact", "tracked", "odor"))
def test_changed_live_trace_or_bad_values_rejected(invalid):
    t = panel(212)
    check_trace(t, [{"steps": 212}])
    if invalid == "odor":
        t["odor"][0, 0, 0] = np.inf
    else:
        t[invalid][0, 250] = 1
    with pytest.raises(ValueError):
        check_trace(t, [{"steps": 212}])


def test_entry_snapshot_and_action_window_differ_from_recorder():
    t = panel()
    t["tracked"][0, ENTRY - 1] = False
    t["applied"][0, ENTRY - 1, 0] = 0.23
    row = dict(
        steps=STEPS,
        collision=False,
        contact="none",
        success=True,
        scenario="occlusion",
        within_distance_fraction=1.0,
        tracking_fraction=1199 / STEPS,
        fixed_window_tracking=599 / 600,
    )
    ref = dict(
        steps=STEPS,
        collision=False,
        tracking_1200=1199 / STEPS,
        outcome="success",
        tracking_600=1.0,
    )
    result = episode(t, 0, row, ref)
    assert result["entry"]["previous_m_s"] == 0.23
    assert result["entry"]["miss_count"] == 1
    with pytest.raises(ValueError, match="windows"):
        episode(t, 0, row, dict(ref, tracking_600=599 / 600))
    t["valid"][0, ENTRY, 2] = 0
    with pytest.raises(ValueError, match="missing odor"):
        episode(t, 0, row, ref)


def test_no_zero_padding_of_dead_cases_in_entry_or_later_medians():
    r = dict(outcome="target", contact=124, entry=None)
    x = dict(miss_count=0, odor_mean=0.1, odor_max=0.2)
    y = dict(x, abs_bearing_deg_t320=25.5)
    groups = entry_by_outcome([r, dict(r, entry=x), dict(r, entry=y)])
    assert groups["collision"]["alive"] == 2
    assert groups["collision"]["episodes"] == 3
    assert groups["collision"]["abs_bearing_deg_t320"] == {"n": 1, "median": 25.5}


def test_pair_oracle_counts_scenes_only_once():
    first = {0: dict(outcome="success"), 1: dict(outcome="too_far"), 2: dict(outcome="wall")}
    second = {2: dict(outcome="wall"), 0: dict(outcome="success"), 1: dict(outcome="success")}
    result = oracle({"u": first, "v": second})
    assert result["any_success"] == 2
    assert result["none_success"] == 1
    assert result["success_histogram"] == {0: 1, 1: 1, 2: 1}
    assert result["pairs"]["u+v"]["first_losses"] == {"too_far": 1}
    with pytest.raises(ValueError, match="unpaired"):
        oracle({"u": first, "v": {1: dict(outcome="success")}})


def test_proof_verifies_bytes_and_rejects_symlinks(tmp_path):
    path = tmp_path / "sample.zip"
    with zipfile.ZipFile(path, "x") as z:
        z.writestr("index", sha(b"expected") + "  file\n")
        z.writestr("file", b"replacement")
    digest = sha(path.read_bytes())
    with checked_zip(path, digest) as z:
        with pytest.raises(ValueError, match="member digest"):
            verified(z, members(z, "index"), "file")
    alias = tmp_path / "link"
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="linked"), checked_zip(alias, digest):
        pytest.fail("linked input accepted")
    with pytest.raises(ValueError, match="digest"), checked_zip(path, "0" * 64):
        pytest.fail("wrong digest accepted")


@pytest.mark.parametrize("bad_key", ("../file", "/file", "file"))
def test_unsafe_or_duplicate_inventory_rejected(bad_key):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("index", (sha(b"") + "  " + bad_key + "\n") * (2 if bad_key == "file" else 1))
        z.writestr(bad_key, b"")
    with zipfile.ZipFile(data) as z:
        with pytest.raises(ValueError, match="ambiguous"):
            members(z, "index")
