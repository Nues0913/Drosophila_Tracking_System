"""Check the pre-encoder interventions and outcome-blind event selection."""

import numpy as np
import pytest
import torch

from scripts.v3.cue_study import ARMS, START, STOP, alter, events, grid


def test_paired_fresh_grid():
    used = set()
    pilots = set()
    for seed in range(1, 6):
        for c in range(4):
            ids, names = grid(seed, c)
            assert ids[:16] == ids[16:] and names == ["occlusion"] * 16 + ["normal"] * 16
            assert not used.intersection(ids)
            used.update(ids)
            pilots.update(grid(seed, c, True)[0])
    assert len(used) == 320 and not used.intersection(pilots)


def test_only_raw_bilateral_values_change_and_puff_is_negative_control():
    n = 2
    obs = dict(
        odor=torch.tensor([[0.3, 0.6], [0.0, 0.0]]).repeat(len(ARMS), 1),
        wind=torch.tensor([[0.8, -0.2], [0.0, 0.0]]).repeat(len(ARMS), 1),
        valid=torch.ones(len(ARMS) * n, 4),
        vision=torch.rand(len(ARMS) * n, 2, 5),
    )
    before = {k: v.clone() for k, v in obs.items()}
    x = alter(obs, n)
    for k in before:
        assert torch.equal(before[k], obs[k])
    assert torch.equal(x["vision"], obs["vision"]) and torch.equal(x["valid"], obs["valid"])
    o = x["odor"].view(len(ARMS), n, 2)
    w = x["wind"].view(len(ARMS), n, 2)
    assert torch.equal(o[0], o[1]) and torch.equal(w[0], w[1])
    assert torch.equal(o[0], o[3]) and torch.equal(w[0], w[2])
    assert torch.equal(o[4], o[2]) and torch.equal(w[4], w[3])
    assert torch.equal(o[2, :, 0], o[0].mean(1)) and torch.equal(o[2, :, 0], o[2, :, 1])
    assert torch.equal(w[3, :, 0], w[0].mean(1)) and torch.equal(w[3, :, 0], w[3, :, 1])
    assert torch.equal(o[5], o[0] / 3) and not o[6].any()
    assert torch.equal(w[0], w[6]) and torch.equal(w[0], w[5])
    assert not w[:, 1].any() and not o[:, 1].any()
    with pytest.raises(ValueError):
        alter(obs, 3)


def test_events_do_not_depend_on_outcome_and_censor_at_first_end():
    d = np.full((1, 1200), 0.6)
    b = np.zeros_like(d)
    v = np.full_like(d, 0.03)
    v[:, 175:180] = -0.03
    d[:, 185:189] = 1.5
    d[:, 190:195] = 1.5
    b[:, 195:204] = np.pi / 2
    b[:, 204:207] = 0
    b[:, 207:211] = np.pi / 2
    live = np.arange(1200)[None, :] < 217
    y = events(dict(d=d, bearing=b, closing=v, live=live))
    assert [(e["kind"], e["t"], e["n"]) for e in y] == [
        ("approach", START, 20),
        ("retreat", 175, 20),
        ("distant", 190, 20),
        ("deviation", 195, 20),
        ("recovery", 211, 6),
    ]


def test_late_events_do_not_mix_visible_and_occluded_intervals():
    shape = (1, 1200)
    d = np.full(shape, 1.0)
    b = np.zeros(shape)
    b[:, STOP - 5 : STOP] = 1.1
    live = np.ones(shape, bool)
    t = dict(d=d, bearing=b, closing=np.zeros(shape), live=live)
    assert events(t) == [dict(row=0, t=STOP - 5, kind="deviation", n=5)]
    b[:, STOP - 5] = np.pi / 4
    assert events(t) == []
