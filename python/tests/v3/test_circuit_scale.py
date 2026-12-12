"""Counterfactual scales must change the loss only, never labels or actions."""

import pytest
import torch
from flytrack_v3.plasticity import Fit, imitation_nll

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


def test_only_teacher_turn_precision_changes():
    log_std = torch.tensor([-0.43, -0.94], requires_grad=True)
    original = log_std.detach().clone()
    mu = torch.ones((2, 4, 2), requires_grad=True)
    y = torch.zeros_like(mu, requires_grad=True)
    for scale in (Fit().turn_scale, Fit(turn_scale="initial").turn_scale):
        loss = imitation_nll(mu, y, log_std, scale, -0.5)
        expected = original.clone()
        if scale == "initial":
            expected[1] = -0.5
        assert loss.shape == (2, 4)
        loss.sum().backward()
        torch.testing.assert_close(mu.grad, (-2 * expected).exp().expand_as(mu))
        assert log_std.grad is None and y.grad is None
        assert torch.equal(log_std, original)
        mu.grad = None
    with pytest.raises(ValueError):
        Fit(turn_scale="other")


def test_robustness_only_changes_large_visible_residuals_and_holds_hidden_labels():
    mu = torch.tensor([[0.1, 0.3], [1.5, -1.5], [1.5, -1.5]], requires_grad=True)
    log_std = torch.tensor([0.5, 0.5]).log().requires_grad_()
    y = torch.zeros_like(mu, requires_grad=True)
    args = (mu, y, log_std, "inherited", -0.5)
    original = imitation_nll(*args)
    cost = imitation_nll(*args, robust_mask=torch.tensor([True, True, False]))
    torch.testing.assert_close(cost[[0, 2]], original[[0, 2]])
    assert cost[1] < original[1]
    cost.sum().backward()
    torch.testing.assert_close(mu.grad, torch.tensor([[0.4, 1.2], [2.0, -2.0], [6.0, -6.0]]))
    assert y.grad is None and log_std.grad is None
    with pytest.raises(ValueError):
        imitation_nll(*args, robust_mask=torch.ones(3))
    with pytest.raises(ValueError):
        Fit(visible_huber=0.7)
