"""Linearized neutral sensitivities respect sign, source location and action order."""

import pytest
import torch

from scripts.v3.circuit_horizon import adjoint, profile


def test_adjoint_matches_autograd_with_inhibition_and_unequal_rates():
    w = torch.tensor([[0.2, -1.3], [0.8, 0.0]], dtype=torch.double)
    v = torch.tensor([[-0.1], [0.3]], dtype=torch.double, requires_grad=True)
    a = torch.tensor([[0.3], [0.94]], dtype=torch.double)
    action = torch.tensor([[0.2, 0.8], [-0.2, 0.9]], dtype=torch.double)
    updated = a * v + (1 - a) * (w @ torch.nn.functional.softplus(v, beta=10))
    loss = (action.T @ updated).flatten()
    expected = torch.cat([torch.autograd.grad(x, v, retain_graph=True)[0] for x in loss], 1)
    slope = (10 * v).sigmoid()
    torch.testing.assert_close(adjoint(w.T, a, slope, action), expected)
    assert not torch.allclose(adjoint(w.T.abs(), a, slope, action), expected)
    assert not torch.allclose(adjoint(w, a, slope, action), expected)


def test_profile_measures_true_peak_between_sample_times_and_zero_channel():
    values = torch.tensor([[0, 0], [4, 0], [2, 0]], dtype=torch.double)
    result = profile(values, (0, 2))
    assert result["peak_step"] == [1, 0]
    assert result["samples"]["2"]["fraction"] == [0.5, 0]
    for invalid in (values[:2], -values, values * torch.nan):
        with pytest.raises(ValueError):
            profile(invalid, (0, 2))
