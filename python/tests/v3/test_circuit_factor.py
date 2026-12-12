"""Separate experimental vectors from the three-coordinate primary artifact."""

import pytest
import torch
from flytrack_v3.circuit import PLASTIC, fingerprint, install
from torch import nn

from scripts.v3.circuit_factor import CONDITIONS, EXTRAS, apply_arm, parameter, values


def simple():
    p = nn.Module()
    p.core = nn.Module()
    p.readout = nn.Module()
    p.readout.speed_weight = nn.Parameter(torch.tensor([-0.16, -0.00347]))
    p.readout.steer_weight = nn.Parameter(torch.ones(5))
    p.core.bias = nn.Parameter(torch.zeros(1847))
    p.core.gain_theta = nn.Parameter(torch.ones(5))
    p.core.gain_delta = nn.Parameter(torch.zeros(2))
    p.core.tau_theta = nn.Parameter(torch.ones(1847))
    return p


@pytest.mark.parametrize("name", EXTRAS)
def test_registered_coordinates_only_and_full_rescue(name):
    p = simple()
    initial = fingerprint(p.state_dict())
    old = values(p, name)
    new = {k: x + 0.003 for k, x in old.items()}
    outputs = set()
    for arm in CONDITIONS:
        apply_arm(p, name, old, new, arm)
        now = values(p, name)
        for k in PLASTIC:
            assert torch.equal(now[k], (new if arm in ("joint", "three") else old)[k])
        assert torch.equal(now[name], (new if arm in ("joint", "extra") else old)[name])
        outputs.add(fingerprint(p.state_dict()))
    assert len(outputs) == 4
    apply_arm(p, name, old, new, "parent")
    assert fingerprint(p.state_dict()) == initial
    with pytest.raises(ValueError, match="unexpected"):
        install(p, new)
    with pytest.raises(ValueError, match="unregistered"):
        apply_arm(p, name, old, {**new, "readout.steer_weight": torch.ones(5)}, "joint")
    with pytest.raises(ValueError, match="outside"):
        apply_arm(p, name, old, {**new, name: new[name] + 1}, "joint")


def test_reject_unknown_groups_and_wrong_speed_shape():
    p = simple()
    for k in ("readout.steer_weight", "readout.speed_bias", "log_std"):
        with pytest.raises(ValueError, match="registered"):
            parameter(p, k)
    p.readout.speed_weight = nn.Parameter(torch.ones(3))
    with pytest.raises(ValueError, match="size"):
        parameter(p, "readout.speed_weight")
