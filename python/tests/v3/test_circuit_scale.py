"""Counterfactual scales must change the loss only, never labels or actions."""

import pytest
import torch

from scripts.v3.circuit_scale_audit import decomposition


def test_likelihood_and_gradient_against_autograd():
    mu = torch.tensor([[0.3, -0.7], [0.0, 3.2]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[0.3, -3.0], [0.0, 1.2]], dtype=mu.dtype)
    log_std = torch.tensor([-0.43, -0.94], dtype=mu.dtype)
    item = decomposition(mu.detach(), y, log_std, -0.5)
    assert item["label_at_bound"] == [0, 1]
    assert item["prediction_outside_bound"] == [0, 1]
    assert item["bound_share_square_error"] == pytest.approx([0, 2.3**2 / (2.3**2 + 4)])
    for name, std in (
        ("inherited", log_std.exp()),
        ("initial", torch.full_like(log_std, -0.5).exp()),
        ("unit", torch.ones_like(log_std)),
    ):
        loss = -torch.distributions.Normal(mu, std).log_prob(y)
        gradient = torch.autograd.grad(loss.sum(), mu)[0]
        result = item["scales"][name]
        assert result["nll"] == pytest.approx(float(loss.detach().sum(dim=1).mean()))
        assert result["grad_rms"] == pytest.approx(gradient.square().mean(0).sqrt().tolist())
        assert result["grad_mean"] == pytest.approx(gradient.mean(0).tolist())


@pytest.mark.parametrize("shape", [(0, 2), (1, 3), (3, 1, 2)])
def test_invalid_axis_rejected(shape):
    with pytest.raises(ValueError):
        decomposition(torch.ones(shape), torch.ones(shape), torch.zeros(2), -0.5)
