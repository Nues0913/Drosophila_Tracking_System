"""Check trajectory order and episode pairing before computing drift."""

from types import SimpleNamespace

import pytest
import torch

from scripts.v3.circuit_compare import paired
from scripts.v3.circuit_history import reference


def test_reference_rebuilds_starts_and_ignores_stored_or_privileged_state():
    class Probe:
        log_std = torch.zeros(2)

        def refresh_rest_state(self, *, full):
            assert full

        def initial_central_state(self, n, device):
            return torch.zeros(n, 2, device=device)

        def forward_code(self, x, s):
            y = s + x
            return SimpleNamespace(central_state=y, dist=SimpleNamespace(mean=y))

    # Blocks can be stored in any order. Two rows are independently advanced.
    data = dict(
        row=torch.tensor([0, 1, 0, 1]),
        block=torch.tensor([1, 0, 0, 1]),
        code=torch.tensor([2.0, 5.0, 1.0, 3.0])[:, None, None].expand(4, 3, 2),
        live=torch.ones(4, 3, dtype=torch.bool),
        initial=torch.full((4, 2), torch.nan),
        teacher=None,
        kinematics=None,
    )
    result, peak = reference(Probe(), data)
    assert result["mean"][:, -1, 0].tolist() == [9.0, 15.0, 3.0, 24.0] and peak == 24
    data["live"][1, -1] = False
    with pytest.raises(ValueError, match="trajectory"):
        reference(Probe(), data)


def test_same_denominator_can_hide_success_to_miss_transition():
    rows = [
        dict(
            world="wind",
            motion="wander",
            scenario="occlusion",
            episode_seed=i,
            success=i == 1,
            collision=i == 2,
            contact="target" if i == 2 else "none",
        )
        for i in (1, 2)
    ]
    changed = [
        dict(rows[1], collision=False, contact="none", success=True),
        dict(rows[0], success=False),
    ]
    result = paired(rows, changed)
    assert result["success_pp"] == 0 and result["collision_pp"] == -50
    assert result["transitions"] == {"success->miss": 1, "target->success": 1}
    with pytest.raises(ValueError, match="align"):
        paired(rows, [rows[0], rows[0]])
    with pytest.raises(ValueError, match="align"):
        paired(rows, [rows[0], dict(rows[1], scenario="normal")])


def test_retention_is_visible_training_only_and_cannot_mutate_parent():
    from flytrack_v3.plasticity import Fit, visible_kl

    x = torch.full((2, 3, 2), 2.0, requires_grad=True)
    y = torch.ones_like(x, requires_grad=True)
    live = torch.tensor([[True, True, True], [True, False, False]])
    hidden = torch.tensor([[True, False, True], [True, True, False]])
    log_std = torch.zeros(2, requires_grad=True)
    loss = visible_kl(x, y, log_std, live, hidden)
    assert loss.item() == 1
    loss.backward()
    assert log_std.grad is None and y.grad is None
    expected = torch.zeros_like(x)
    expected[0, 1] = 1
    assert torch.equal(x.grad, expected)
    assert visible_kl(x, y, log_std, live, live).item() == 0
    with pytest.raises(ValueError):
        visible_kl(x, y, log_std, live.float(), hidden)
    with pytest.raises(ValueError):
        Fit(visible_kl=-0.001)


def test_equation_10_probe_keeps_unselected_coefficients_and_does_not_mutate():
    from scripts.v3.circuit_speed_probe import estimate

    x = torch.tensor([[0.0, 2.0], [0.0, -2.0], [1.0, 0.0], [1.0, 0.0]])
    y = torch.tensor([4.0, -4.0, 0.0, 0.0])
    hidden = torch.tensor([True, True, False, False])
    base = torch.tensor([0.8, 0.0])
    bias = torch.tensor(0.0)
    w = estimate(x, y, ~hidden, hidden, base, bias, [1])
    torch.testing.assert_close(w, torch.tensor([0.8, 2.0]))
    assert torch.equal(base, torch.tensor([0.8, 0.0]))
    with pytest.raises(ValueError):
        estimate(x, y, ~hidden, hidden, base, bias, [0, 1, 2])
    with pytest.raises(ValueError):
        estimate(x, y, hidden, hidden, base, bias, [1])
