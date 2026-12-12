from types import SimpleNamespace

import pytest
import torch

from scripts.v3.modality_audit import enabled, inputs, inspect


class FakeAdapter:
    def __init__(self, v, *, leaky=False, accept_truth=False):
        self.mask = torch.tensor(enabled(v))
        self.policy = SimpleNamespace(encoder=SimpleNamespace(enabled=self.mask))
        self.leaky = leaky
        self.accept_truth = accept_truth

    def initial_state(self, n, device):
        return torch.zeros(n, 4, device=device)

    def __call__(self, obs, state):
        if not self.accept_truth and "agent_pose" in obs:
            raise ValueError("actor accepts only contracted observations")
        flags = obs["valid"]
        if flags.size(1) == 3:
            flags = torch.cat((flags, torch.zeros(1, 1)), dim=1)
        values = torch.cat(
            (
                obs["vision"].mean(2),
                obs["odor"].mean(1, keepdim=True),
                obs.get("wind", torch.zeros(1, 2)).mean(1, keepdim=True),
            ),
            1,
        )
        valid = flags.bool() & self.mask
        hidden = state + torch.where(valid, values, 0.0)
        if self.leaky:
            hidden += values
        return torch.zeros(1, 2), hidden, torch.ones(1, 2)


@pytest.mark.parametrize("v", ["V3", "VO3", "O3", "GRU3", "ER3", "RW3"])
def test_absent_and_dropped_inputs_are_changed_without_altering_enabled_data(v):
    trajectory = list(inputs(50, v, 1430))
    assert len(trajectory) == 10
    mask = enabled(v)
    for a, b in trajectory:
        for i in range(4):
            if mask[i]:
                assert a["valid"][0, i] == b["valid"][0, i]
            else:
                assert a["valid"][0, i] != b["valid"][0, i]
    result = inspect(FakeAdapter(v), 50, v, 1430)
    assert result["paired_steps"] == 10 and result["privileged_key_rejected"]
    assert result["absent_wind_equal"] and result["equal_after_reset"]


def test_state_divergence_fails_even_when_action_is_identical():
    with pytest.raises(AssertionError):
        inspect(FakeAdapter("V3", leaky=True), 20, "V3", 42)
    with pytest.raises(ValueError, match="privileged"):
        inspect(FakeAdapter("O3", accept_truth=True), 20, "O3", 42)
    with pytest.raises(ValueError, match="modality"):
        inspect(FakeAdapter("ER3"), 20, "V3", 42)
