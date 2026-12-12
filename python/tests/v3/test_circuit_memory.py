"""Central-state transplants use real matched prefixes and identical suffixes."""

import pytest
import torch

from scripts.v3.circuit_memory import differences, direction, histories


def setup_data():
    x = torch.arange(8 * 1200).view(8, 1200, 1).float()
    t = torch.arange(1200)[None].expand(8, -1)
    live = torch.ones_like(t, dtype=torch.bool)
    live[2, 175:] = False
    data = dict(
        code=x.reshape(120, 80, 1),
        live=live.reshape(120, 80),
        occluded=((t >= 161) & (t < 760)).reshape(120, 80),
        row=torch.arange(8).repeat_interleave(15),
        block=torch.arange(15).repeat(8),
    )
    inputs = [
        dict(
            world=w, steps=1200, episodes=[9, 10, 11, 12], motion_wander=[False, True, True, False]
        )
        for w in ("wind", "v1compat")
    ]
    return data, inputs


def test_episode_matching_is_within_world_and_motion_and_preserves_censoring():
    data, inputs = setup_data()
    stream, onset, active, pair, matches = histories(data, inputs)
    assert stream.shape == (8, 1200, 1) and onset == 161
    assert pair.tolist() == [3, 2, 1, 0, 7, 6, 5, 4]
    assert matches[0] == dict(world="wind", wander=False, episode=9, donor=12)
    assert active.sum(1).tolist() == [599, 599, 14, 599, 599, 599, 599, 599]
    data["occluded"][2, 0] = True
    with pytest.raises(ValueError, match="timing"):
        histories(data, inputs)


def test_sham_and_censored_rows_are_checked_separately():
    v = torch.zeros(8, 3)
    v[2, 1] = 2.0
    v[3, 0] = 3.0
    live = torch.tensor([True, False])
    r = differences(v[:, :2], v, v, 2, live)
    assert r["donor"]["mean_abs"] == [0.0, 2.0]
    assert r["reset"]["max_abs"] == [0.0, 0.0]
    v[6, 0] = 1.0
    with pytest.raises(ValueError, match="sham"):
        differences(v[:, :2], v, v, 2, live)


def test_direction_distinguishes_carry_from_reversal_and_absent_excitation():
    before = torch.tensor([[1, -1], [-1, 2], [0, 3]], dtype=torch.float32)
    after = torch.tensor([[0.5, 2], [-0.5, -4], [1, 0]], dtype=torch.float32)
    keep = torch.tensor([True, True, False])
    measured = direction(before, after, keep)
    assert measured["n"] == 2
    assert measured["slope"] == [0.5, -2]
    assert measured["before_rms"] == pytest.approx([1, 2.5**0.5])
    assert direction(before, after, ~keep)["slope"] == [None, 0]
    empty = direction(before, after, keep & ~keep)
    assert empty["n"] == 0 and empty["slope"] == empty["after_rms"] == [None, None]
    with pytest.raises(ValueError, match="unaligned"):
        direction(before, after, keep.int())
