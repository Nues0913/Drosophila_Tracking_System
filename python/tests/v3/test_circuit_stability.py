"""Check stability inequalities independently of training objective quality."""

import numpy as np
import pytest
import torch
from flytrack_v3.plasticity import Fit
from flytrack_v3.stability import diagonal, scales


def test_diagonal_is_a_verified_bound_not_a_convergence_estimate():
    rows = [0, 1, 2, 0]
    columns = [1, 2, 0, 2]
    weights = [-1.5, 0.45, 0.4, 0.12]
    d, bound = diagonal(rows, columns, weights, 3)
    a = np.zeros((3, 3))
    a[rows, columns] = weights
    assert abs(a).sum(1).max() > 1
    assert bound.max() < 1
    np.testing.assert_allclose(bound, (np.abs(a) @ d) / d)
    decay = np.array([0.4, 0.2, 0.98])
    step = np.diag(decay) + (1 - decay[:, None]) * abs(a)
    beta = max(decay + (1 - decay) * bound)
    assert max(abs(np.linalg.eigvals(step))) <= beta < 1
    assert diagonal([0, 1], [1, 0], [-1.01, 1.01], 2)[1].max() > 1
    with pytest.raises(ValueError, match="finite"):
        diagonal([0], [0], [np.nan], 1)
    with pytest.raises(ValueError, match="square"):
        diagonal([3], [1], [1.0], 3)


def test_budget_limits_shared_excitatory_and_inhibitory_magnitudes():
    rows = torch.tensor([0, 0, 1, 1, 2])
    labels = torch.tensor([0, 1, 0, 2, 3])
    cost = torch.tensor([0.4, 0.3, 0.7, 0.15, 0.5])
    cap = torch.tensor([0.99, 0.99, 0.99])
    parent = torch.ones(4)
    proposal = torch.tensor([3.0, 0.8, 1.2, 1.3])
    alpha = scales(parent, proposal, labels, rows, cost, cap)
    result = torch.where(proposal > parent, torch.lerp(parent, proposal, alpha), proposal)
    total = torch.zeros_like(cap).scatter_add_(0, rows, cost * result[labels])
    assert (total <= cap + 1e-6).all()
    assert result[0] < proposal[0] and result[0] > parent[0]
    assert result[1] == proposal[1] and result[3] == proposal[3]
    assert alpha[2] == alpha[0]
    torch.testing.assert_close(total[1], cap[1])
    assert Fit(row_cap=0.99).row_cap == 0.99
    with pytest.raises(ValueError, match="plasticity"):
        Fit(row_cap=1)


def test_neutral_screen_requires_all_signed_blocks_and_rejects_drift():
    from flytrack_v3.stability import neutral_passes

    safe = [dict(finite=True, end_s=t, max_abs=0.82, drift=0.001) for t in range(8, 65, 8)]
    assert neutral_passes(safe)
    assert not neutral_passes(safe[:-1])
    for bad in (dict(finite=False), dict(drift=0.12), dict(max_abs=1e6)):
        assert not neutral_passes([*safe[:-1], {**safe[-1], **bad}])
