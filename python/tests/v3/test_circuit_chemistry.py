"""Supervised counterfactual branches share the frozen sensory encoding."""

import math
from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.model.sensory import CodeLayout
from flytrack_v3.chemistry import alternatives, contrast, pair_cost
from flytrack_v3.plasticity import Fit


def test_odor_contrast_cancels_shared_adaptation_with_two_sided_input():
    c = torch.tensor([[0.2, 0.1], [0.4, 0.7], [0.2, 0.0], [0.0, 0.0]])
    k = torch.tensor([[0.13, 0.3], [1.0, 0.2], [0.5, 0.6], [1.0, 0.5]])
    hill = c[:, :, None].square() / (c[:, :, None].square() + k[:, None, :].square())
    value, mask = contrast(hill, 2.0)
    assert mask.tolist() == [True, True, True, False]
    torch.testing.assert_close(value, torch.tensor([1 / 3, -3 / 11, 1.0, 0.0]))
    torch.testing.assert_close(contrast(hill.flip(-2), 2.0)[0], -value)


def test_contingent_pair_is_isolated_from_normal_steps_and_invalid_wind():
    sensor = SimpleNamespace(
        layout=CodeLayout(features_per_eye=2, odor_channels=2),
        shared_adaptation=True,
        hill_n=2.0,
        contract=SimpleNamespace(antenna_angle_deg=45.0),
    )
    cfg = Fit(odor_turn=1.0, wind_turn=0.5)
    code = torch.ones(2, 3, 14)
    code[..., 4:8] = torch.tensor([0.5, 0.5, 0.2, 0.2])
    code[1, 2, -1] = 0
    copy = code.clone()
    hidden = torch.tensor([[False, True, True]]).expand(2, -1)
    live = torch.ones_like(hidden)
    live[0, 2] = False
    swap = torch.tensor([True, False])
    altered, diff, mask = alternatives(code, hidden, live, sensor, cfg, swap)
    assert torch.equal(code, copy)
    assert torch.equal(altered[:, 0], code[:, 0])
    assert torch.equal(altered[1, 2], code[1, 2])
    assert torch.equal(altered[0, 1, 4:6], code[0, 1, 6:8])
    assert torch.equal(altered[..., :4], code[..., :4])
    assert torch.equal(altered[..., -4:], code[..., -4:])
    assert mask.tolist() == [[False, True, False]] * 2
    torch.testing.assert_close(diff[:, 1], torch.tensor([-2 / 3, math.pi / 4]))
    actions = torch.zeros(2, 3, 2, requires_grad=True)
    alt = torch.zeros_like(actions, requires_grad=True)
    pair_cost(actions, alt, diff, mask).backward()
    assert not actions.grad[~mask].count_nonzero()
    assert torch.equal(actions.grad, -alt.grad)
    sensor.shared_adaptation = False
    with pytest.raises(ValueError, match="shared"):
        alternatives(code, hidden, live, sensor, cfg, swap)
