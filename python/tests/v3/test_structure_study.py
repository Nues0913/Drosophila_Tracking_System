"""Small, offline regressions for the registered structure and history experiments."""

import numpy as np
import pytest
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.contracts import SensorContractV2
from flytrack_v3.circuit import GRAPH

from scripts.v3.structure_audit import (
    BRANCH,
    LAT,
    bounded,
    distances,
    dn_contrast,
    fixed_point,
    hops,
    propagation,
    trace,
)
from scripts.v3.structure_response import (
    CELLS,
    CONTROLS,
    LEVELS,
    control_masks,
    level_outcomes,
    observations,
    reversal,
    transplant,
)


def test_hop_filter_cannot_rescue_nodes_after_sign_removal():
    u, v = np.array([0, 1, 2, 3, 2]), np.array([1, 2, 3, 2, 4])
    cells = np.arange(5)
    seeds = {k: cells == 0 if k == "odor" else cells < 0 for k in BRANCH}
    limits = {"visual": 2, "odor": 3, "wind": 2, "motor": 2}
    # The seed itself has no <=2-hop path to motor 4. A bounded intersection
    # cannot retain nodes that lose their only source or their only bridge.
    d = distances(seeds, cells == 4, u, v, cells >= 0)
    assert d["motor"].tolist() == [3, 2, 1, 2, 0]
    assert hops(cells == 0, u, v, 2).tolist() == [0, 1, 2, -1, -1]
    assert hops(cells == 0, u, v).tolist() == [0, 1, 2, 3, 3]
    assert bounded(d, limits).tolist() == [False, True, True, True, True]
    assert not fixed_point(seeds, cells == 4, u, v, bounded(d, limits), limits).any()
    seeds["odor"] = cells == 1
    keep = bounded(distances(seeds, cells == 4, u, v, cells >= 0), limits)
    np.testing.assert_array_equal(fixed_point(seeds, cells == 4, u, v, keep, limits), keep)
    assert not fixed_point(seeds, cells == 4, u, v, keep & (cells != 2), limits).any()


def test_signed_fan_in_counts_inactive_inputs_and_rejects_unknowns():
    u, v, w = np.array([0, 1, 2]), np.array([2, 2, 3]), np.array([10.0, 30.0, 50.0])
    x = np.array([[1.0, 1.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    first, second, *_ = propagation(u, v, w, np.array([1, -1, 1, 1]), x)
    np.testing.assert_allclose(first[2], [0.225, -0.45])
    np.testing.assert_allclose(second[3], 0.9 * first[2])
    with pytest.raises(ValueError, match="unsigned"):
        next(propagation(u, v, w, np.array([1, np.nan, 1, 1]), x))


def test_original_figure_two_contrasts_and_arrival_steps():
    assert file_sha256(LAT) == GRAPH
    with np.load(LAT) as a:
        seeds = {k: a["input_mask"] == flag for k, flag in BRANCH.items()}
        curves = trace(
            a["node_ids"],
            a["type_names"][a["type_index"]],
            a["side"],
            a["sign"].astype(float),
            seeds,
            a["pre"],
            a["post"],
            a["synapse_count"],
        )
    c = dn_contrast(curves, seeds)
    assert c["odor"][0] == 0 and c["odor"][1] > 0
    for name, expected, hop in [("visual", 5.5e-4, 1), ("odor", 6.9e-6, 2), ("wind", 9.7e-5, 3)]:
        assert len(c[name]) == 12 and np.argmax(c[name]) + 1 == hop
        assert max(c[name]) == pytest.approx(expected, rel=0.006)


def test_control_cells_match_signs_and_never_include_the_six_sites_or_other_dns():
    with np.load(LAT) as a:
        names = a["type_names"][a["type_index"]]
        signs = a["sign"]
    masks = control_masks(names, signs)
    assert masks["speed_DN"].sum() == 4
    targets = np.logical_or.reduce([masks[k] for k in CELLS])
    for k in CELLS:
        for seed in CONTROLS:
            mask = masks[f"{k}_{seed}"]
            assert not (mask & targets).any()
            assert not np.isin(names[mask], ("DNa01", "DNa02", "DNa03")).any()
            np.testing.assert_array_equal(np.sort(signs[mask]), np.sort(signs[masks[k]]))


def test_paired_state_swap_is_symmetric_local_and_resets_exactly():
    states = torch.arange(36).view(6, 6)
    before = states.clone()
    m = np.array([False, True] * 3)
    rows = transplant(states, {"site": m})
    for k in ("sham", "restored", "reference", "orn"):
        assert torch.equal(rows[k], before)
    other = before[[1, 0, 3, 2, 5, 4]]
    for k in ("central", "both"):
        assert torch.equal(rows[k], other)
    assert torch.equal(rows["site"][:, m], other[:, m])
    assert torch.equal(rows["site"][:, ~m], before[:, ~m])
    assert torch.equal(states, before)


def test_stimuli_have_shared_post_input_and_no_hidden_state_or_geometry():
    c = SensorContractV2()
    stim = observations(c, True)
    assert set(stim) == {"odor", "vision", "wind", "valid"}
    torch.testing.assert_close(stim["odor"][0], stim["odor"][1].flip(0))
    torch.testing.assert_close(stim["wind"][4], stim["wind"][5].flip(0))
    assert stim["wind"][4, 0] > stim["wind"][4, 1]
    for levels in (False, True):
        post = observations(c, False, levels)
        for z in post.values():
            assert torch.equal(z[::2], z[1::2])
        if levels:
            assert len(LEVELS) == 9
            for i, (high, low, bg) in enumerate(LEVELS):
                y = observations(c, True, True)["odor"][2 * i : 2 * i + 2]
                assert torch.equal(y, torch.tensor([[high, high], [low, low]]))
                assert (post["odor"][2 * i] == bg).all()


def test_velocity_sign_and_exact_zero_background_null():
    assert reversal(1e-5, -0.1) == "small"
    assert reversal(0.1, 0.02) == "same"
    assert reversal(-0.001, 0.01) == "reversed"
    arms = {
        name: {"action": np.zeros((18, 2)), "dn_abs_max": np.zeros(18)}
        for name in ("orn", "central", "both", "reference")
    }
    data = {"active_last": [[0.1, 0]] * 9, "history": {40: arms}}
    arms["both"]["action"][1, 0] = -0.1
    assert level_outcomes(data) == ["reversed"] + ["small"] * 8
    arms["orn"]["action"][4, 0] = 1e-7
    with pytest.raises(AssertionError):
        level_outcomes(data)
