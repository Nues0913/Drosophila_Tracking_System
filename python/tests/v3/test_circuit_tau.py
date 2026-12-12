"""Check the Adam bound with explicit weights and actual optimizer states."""

import math

import pytest
import torch

from scripts.v3.circuit_tau import adam_bound


@pytest.mark.parametrize("n", [1, 10, 96])
def test_adam_bound_is_valid_and_sharp_for_final_step(n):
    b1, b2 = 0.9, 0.999
    w1 = [(1 - b1) * b1**i / (1 - b1**n) for i in range(n)]
    w2 = [(1 - b2) * b2**i / (1 - b2**n) for i in range(n)]
    exact = math.sqrt(sum(u * u / v for u, v in zip(w1, w2, strict=True)))
    rates = [0] * (n - 1) + [0.01]
    bound = adam_bound(rates, (b1, b2))
    assert bound == pytest.approx(0.01 * exact)
    x = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = torch.optim.Adam([x], lr=0.0, betas=(b1, b2), eps=1e-12)
    for i, lr in enumerate(rates):
        k = n - 1 - i
        x.grad = torch.tensor([(-1) ** i, w1[k] / w2[k]], dtype=x.dtype)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.step()
    assert x.detach().abs().max() <= bound + 1e-12
    assert x.detach()[1].item() == pytest.approx(-bound)


def test_adam_fresh_round_and_invalid_rates():
    assert adam_bound([0.001], (0.9, 0.999)) == pytest.approx(0.001)
    for rates in ([], [-1], [math.nan], [math.inf]):
        with pytest.raises(ValueError):
            adam_bound(rates, (0.9, 0.999))
