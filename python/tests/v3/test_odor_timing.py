"""Checks for paired A-only history experiments and censoring."""

import numpy as np
import pytest
import torch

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


def test_history_arms_are_independent_and_crossed():
    x = torch.tensor([[1], [2]])
    code, voltage = compose(x, -x, x * 10, -x * 10)
    assert code[:, 0].tolist() == [1, 2, 1, 2, -1, -2, -1, -2, 1, 2]
    assert voltage[:, 0].tolist() == [10, 20, -10, -20, 10, 20, -10, -20, 10, 20]
    assert torch.equal(x, torch.tensor([[1], [2]]))
