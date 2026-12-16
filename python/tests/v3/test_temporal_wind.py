"""Timing, paired scores and stopping rule for the offline directional-wind check."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.v3.temporal_wind import (
    LAG,
    N,
    contrasts,
    measure,
    record_states,
    replay,
    stats,
    symmetric,
    warrants_closure,
)


def test_balanced_wind_preserves_sum_odor_visual_and_validity():
    x = torch.randn((5, 6, 298))
    original = x.clone()
    z = symmetric(x)
    assert torch.equal(x, original)
    assert torch.equal(z[..., :292], x[..., :292]) and torch.equal(z[..., 294:], x[..., 294:])
    assert torch.equal(z[..., 292], z[..., 293])
    torch.testing.assert_close(z[..., 292:294].sum(-1), x[..., 292:294].sum(-1))
    assert torch.equal(symmetric(z), z)
    with pytest.raises(ValueError):
        symmetric(x[..., :-1])


class Accumulator:
    def initial_central_state(self, n, device):
        return torch.zeros(n, 1, device=device)

    def forward_code(self, x, state):
        d = (x[:, 292] - x[:, 293]).unsqueeze(1)
        new = state + d
        return SimpleNamespace(
            central_state=new,
            dist=SimpleNamespace(mode=lambda: torch.cat([d, new], 1)),
            aux={"dn_rates": new.repeat(1, 10)},
        )


def test_prefix_and_recent_segments_meet_without_gaps():
    frames = torch.zeros((25, N, 298))
    frames[:, :, 292] = torch.arange(N) + 1
    lanes = np.array([4, 12, 43])
    split = np.array([1, 2, 8])
    p = Accumulator()
    state = record_states(p, frames, lanes, split)
    np.testing.assert_array_equal(state[:, 0, 0].numpy(), (lanes + 1) * split)
    assert torch.count_nonzero(state[:, 1]) == 0
    x = frames[split[None, :] + np.arange(LAG + 1)[:, None], lanes]
    for mask in range(4):
        y = replay(p, symmetric(x) if mask & 2 else x, state[:, mask & 1])
        got = y[:, 0, 1]
        expected = (lanes + 1) * ((0 if mask & 1 else split) + (0 if mask & 2 else LAG + 1))
        np.testing.assert_array_equal(got, np.broadcast_to(expected, (3,)))


def test_alignment_does_not_use_padding_or_reward_zero_turns():
    y = np.zeros((2, 3, 4, 12))
    y[0, :, 0, 1] = [0, -0.1, 0.5]
    y[1, :, 0, 1] = [1, 1, 999]
    directions = np.array([[1, -1, 1], [1, -1, 1]])
    active = np.array([[1, 1, 1], [1, 1, 0]], bool)
    z = measure(y, directions, active)
    np.testing.assert_allclose(z[:, 0, 0], [2 / 3, 0.5])
    np.testing.assert_allclose(z[:, 0, 1], [0.2, 0])
    assert (z[:, 1:] == 0).all()
    with pytest.raises(ValueError):
        measure(y, directions, active & False)


def test_closure_requires_two_motions_and_the_opportunity_group():
    terms = contrasts(np.array([0.40, 0.45, 0.30, 0.55]))
    assert terms["old_main"] + terms["recent_main"] == pytest.approx(terms["both_minus_original"])

    def group(n):
        x = np.zeros((n, 4, 3))
        x[:, 3, 0] = 0.1
        return stats(x, np.arange(n) % 2)

    trial = dict(all=group(35), curved=group(17), wander=group(18), opportunity=group(12))
    assert warrants_closure(trial)
    assert not warrants_closure(dict(trial, opportunity={"n": 11}))
    assert not warrants_closure(dict(trial, wander={"n": 0}))
    trial["all"]["correct"]["both_minus_original"]["interval"][0] = 0.0
    assert not warrants_closure(trial)
