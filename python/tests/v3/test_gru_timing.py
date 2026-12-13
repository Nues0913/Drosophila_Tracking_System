"""Validate the actual one-second intervention clock without a trained model."""

from types import SimpleNamespace

import pytest
import torch

from scripts.v3 import gru_timing as timing


class Policy:
    variant = "GRU2"
    contract = object()
    log_std = torch.zeros(2)

    @staticmethod
    def initial_central_state(n, device):
        return torch.zeros(n, 2, device=device)

    @staticmethod
    def initial_sensory_state(n, device):
        return None

    @staticmethod
    def forward_code(code, h):
        merged = code + h
        return SimpleNamespace(central_state=merged, dist=SimpleNamespace(mode=lambda: merged))


def test_rejects_unknown_model_before_reading_inputs():
    with pytest.raises(ValueError, match="comparator"):
        timing.Timing(Policy(), 1)


def test_timing_recovers_original_actions_and_never_uses_another_arm(monkeypatch):
    monkeypatch.setattr(timing, "GRUPolicyV2", Policy)
    monkeypatch.setattr(timing, "observations", lambda obs, contract: obs)
    monkeypatch.setattr(timing, "replicate", lambda s, h, k: (None, h.repeat(k, 1)))

    def step(p, obs, s, h, reset):
        return p.forward_code(obs["x"], torch.where(reset[:, None], 0.0, h)), s, obs["x"]

    monkeypatch.setattr(timing, "policy_step", step)
    a = timing.Timing(Policy(), 1)
    k = len(timing.GROUPS)
    a.reset(k, "cpu")
    previous = torch.zeros(k, 2)
    states = []
    commands = []
    for t in range(timing.RELEASE + 1):
        x = torch.full((k, 2), float(t + 1))
        if t > timing.ONSET:
            x += torch.arange(k)[:, None]
        actual = a.act({"x": x}, torch.zeros(k, dtype=torch.bool))
        expected = (previous + x).clone()
        states.append(previous.clone())
        previous = expected.clone()
        commands.append(expected.clone())
        if timing.ONSET <= t < timing.RELEASE:
            for i in range(2, 8):
                axis = i % 2
                if i < 4:
                    expected[i, axis] = x[i, axis]
                elif i < 6:
                    expected[i, axis] = x[i, axis] + states[t - 20][i, axis]
                else:
                    expected[i, axis] = commands[t - 20][i, axis]
            expected[8:, 0] = torch.tensor([0.18, 0.2, 0.22])
        assert torch.equal(expected, actual)


def test_reset_discards_preceding_episode_history():
    x = torch.randn(len(timing.GROUPS), 2, 2)
    ready = torch.ones(x.shape[:2], dtype=torch.bool)
    ready[:, 1] = False
    out = timing.timed_commands(Policy(), x, torch.zeros_like(x[0]), x.clone(), x + 1, x * 2, ready)
    assert torch.equal(out[:, 1], x[:, 1])
    assert torch.equal(out[6, 0, 0], 2 * x[6, 0, 0])


def test_moment_check_catches_wrong_clamp_or_variation():
    from scripts.v3.gru_timing_report import validate_command

    row = dict(
        intervention="fixed20",
        window_live_steps=50,
        speed_sum=10.0,
        speed_sq_sum=2.0,
        turn_abs_sum=0.0,
    )
    validate_command(row)
    for field, bad in (("speed_sum", 8.0), ("speed_sq_sum", 2.01), ("turn_abs_sum", -1.0)):
        with pytest.raises(ValueError):
            validate_command({**row, field: bad})
