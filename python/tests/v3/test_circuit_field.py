"""Center-bearing bins are mutually exclusive and independent of teacher labels."""

import math

import pytest
import torch
from flytrack_v2.contracts import SensorContractV2

from scripts.v3.circuit_field import classify, counts


def test_correct_eye_wraps_and_boundary_is_reported():
    b = torch.deg2rad(torch.tensor([80, -80, 80, 0, -105, 125, 180, 270, 0.0]))
    eyes = torch.tensor([[1, 0], [0, 1], [0, 1], [0, 0], [0, 1], [1, 1], [1, 1], [0, 1], [1, 1]])
    hidden = torch.arange(9) == 8
    m, edge = classify(b, eyes, hidden, SensorContractV2())
    assert edge.nonzero().flatten().tolist() == [4]
    assert m["supported"][[0, 1, 7]].all()
    assert m["unavailable"][[2, 3]].all()
    assert m["outside"][[5, 6]].all() and m["hidden"][8]
    assert (torch.stack(list(m.values())).int().sum(0) == 1).all()
    with pytest.raises(ValueError):
        classify(b, eyes * 2, hidden, SensorContractV2())


def test_terminal_and_warmup_are_removed_from_saturation_counts():
    cfg = dict(worlds=["wind"], scenarios=["normal", "occlusion", "noise", "conflict"])
    meta = dict(world="wind", episodes=[10], counts=[0, 0, 1, 0], motion_wander=[1], samples=3)
    code = torch.ones(1, 4, 12)
    kin = torch.zeros(1, 4, 4)
    kin[0, 1, 1] = math.pi
    data = dict(
        row=torch.tensor([0]),
        live=torch.tensor([[True, True, True, False]]),
        code=code,
        demonstrated=torch.ones(1, 4, dtype=torch.bool),
        kinematics=kin,
        occluded=torch.zeros(1, 4, dtype=torch.bool),
        teacher=torch.tensor([[[0.0, 1.5], [0.1, -1.5], [0.2, 0.3], [0.3, 1.5]]]),
    )
    selected = counts(data, meta, cfg, SensorContractV2(), 1)
    assert selected["noise/outside"]["turn_limit"] == 1
    assert selected["noise/supported"]["turn_limit"] == 0
    assert sum(cell["live"] for cell in selected.values()) == 3
    assert sum(cell["eligible"] for cell in selected.values()) == 2
