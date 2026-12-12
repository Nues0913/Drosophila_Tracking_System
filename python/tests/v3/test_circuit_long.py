"""Long BPTT may cross a recorded chunk boundary, never an episode boundary."""

import pytest
import torch
from flytrack_v3.plasticity import Fit

from scripts.v3.circuit_data import join_history
from scripts.v3.circuit_tau import TAU, budget


def histories():
    # Shuffled rows, a collision in block one of row 1 and four complete blocks of row 0.
    row = torch.tensor([0, 1, 0, 0, 1, 0])
    block = torch.tensor([2, 1, 1, 3, 0, 0])
    time = block[:, None] * 4 + torch.arange(4)
    return dict(
        row=row,
        block=block,
        live=(row[:, None] == 0) | (time <= 5),
        code=(100 * row[:, None] + time)[..., None],
        world=row.clone(),
        initial=(row * 100 + block * 4)[:, None],
        case=2 * row[:, None].expand(-1, 4),
    )


def test_real_time_order_masks_and_initial_states():
    data = histories()
    assert join_history(data, 1) is data
    joined = join_history(data, 3)
    assert joined["live"].shape == (3, 12)
    assert joined["live"].sum() == data["live"].sum() == 22
    for i, (row, block) in enumerate(zip(joined["row"], joined["block"], strict=True)):
        start = 100 * row + 12 * block
        length = (6 if row else 16) - 12 * block
        valid = joined["live"][i]
        assert joined["initial"][i, 0] == start
        assert joined["world"][i] == row
        assert torch.equal(valid, torch.arange(12) < length)
        assert torch.equal(joined["code"][i, valid, 0], torch.arange(valid.sum()) + start)
        assert (joined["case"][i, valid] == row * 2).all()
    assert not joined["code"][joined["row"] == 1, 8:].any()
    assert data["code"][0, 0, 0] == 8


@pytest.mark.parametrize("defect", ["gap", "restart", "world", "duplicate", "hole", "shape"])
def test_discontinuous_or_misaligned_histories_fail(defect):
    data = histories()
    if defect == "gap":
        data["block"][3] = 4
    elif defect == "restart":
        data["live"][2, -1] = False
    elif defect == "world":
        data["world"][3] = 1
    elif defect == "duplicate":
        data["block"][3] = 2
    elif defect == "hole":
        data["live"][2, 2] = False
    elif defect == "shape":
        data["code"] = data["code"][:, :-1]
    with pytest.raises(ValueError):
        join_history(data, 3)


@pytest.mark.parametrize(
    "kw",
    [
        {"chemical_factor": 1},
        {"tau_factor": 0},
        {"row_cap": 0.99},
        {"coordinates": "all"},
        {"join_blocks": 2},
        {"join_blocks": True},
    ],
)
def test_locked_gain_configuration(kw):
    args = dict(coordinates="tau", chemical_factor=0, tau_factor=10, join_blocks=3, lr=0.002)
    assert Fit(**args).tau_factor * args["lr"] == 0.020
    with pytest.raises(ValueError):
        Fit(**(args | kw))


def test_recorded_adam_budget_only_uses_one_parameter_group():
    x = torch.nn.Parameter(torch.zeros(3))
    opt = torch.optim.Adam([x], lr=0.020)
    x.grad = torch.ones_like(x)
    opt.step()
    fit = dict(coordinates="tau", lr=0.002, tau_factor=10, tau_radius=10)
    state = dict(
        optimizer=opt.state_dict(),
        identity={"fit": fit},
        step=1,
        history=[[0.5]],
        weights={TAU: x.detach()},
    )
    card = {"history_fields": [TAU]}
    result = budget(state, card)
    assert result["rate_sum"] == result["max_theta_distance"] == 0.020
    assert result["coordinates_with_second_moment"] == 3
    fit["coordinates"] = "vectors"
    with pytest.raises(ValueError, match="ordered"):
        budget(state, card)
