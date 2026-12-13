"""Separate experimental vectors from the three-coordinate primary artifact."""

from types import SimpleNamespace

import pytest
import torch
from flytrack_v3.circuit import PLASTIC, changes, fingerprint, frozen_fingerprint, install
from torch import nn

from scripts.v3.circuit_factor import CONDITIONS, EXTRAS, apply_arm, parameter, values
from scripts.v3.circuit_ppo import SPEED_GROUP, SPEED_STUDY
from scripts.v3.circuit_world import SPEED_VARIANT, evaluate, evaluation_identity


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


def test_joint_development_uses_both_weights_and_cannot_be_a_primary_model():
    p = simple()
    p.variant = "VO2"
    p.config = SimpleNamespace(init_seed=1)
    circuit = SimpleNamespace(
        policy=p, initial_frozen=frozen_fingerprint(p), initial_dynamics=fingerprint(changes(p))
    )
    old = values(p, SPEED_GROUP)
    new = {k: x + 0.002 for k, x in old.items()}
    assert evaluation_identity(circuit)["variant"] == "VO2"
    apply_arm(p, SPEED_GROUP, old, new, "three")
    ordinary = evaluation_identity(circuit)
    assert ordinary["variant"] == "VO2-development"
    apply_arm(p, SPEED_GROUP, old, new, "joint")
    card = dict(
        identity=dict(
            algorithm=SPEED_STUDY, extra=SPEED_GROUP, frozen=circuit.initial_frozen, control="fixed"
        ),
        step=306,
        vectors="joint",
        dynamics=fingerprint(new),
        audit=dict(
            actual_nonvector_hash=frozen_fingerprint(p),
            neutral=dict(dynamics=ordinary["dynamics"]),
        ),
    )
    assert evaluation_identity(circuit, card) == dict(
        variant=SPEED_VARIANT,
        dynamics=fingerprint(new),
        intervention_only=True,
        study_vectors="joint",
        control_vectors="fixed",
    )
    with pytest.raises(ValueError, match="non-core"):
        evaluation_identity(circuit)
    for bad in (
        dict(card, step=288),
        dict(card, dynamics=ordinary["dynamics"]),
        dict(card, identity=dict(card["identity"], extra="core.bias")),
    ):
        with pytest.raises(ValueError, match="joint"):
            evaluation_identity(circuit, bad)
    for arm in ("parent", "extra", "three"):
        apply_arm(p, SPEED_GROUP, old, new, arm)
        with pytest.raises(ValueError, match="joint"):
            evaluation_identity(circuit, card)
    apply_arm(p, SPEED_GROUP, old, new, "joint")
    with torch.no_grad():
        p.readout.steer_weight[0] += 0.005
    with pytest.raises(ValueError, match="joint"):
        evaluation_identity(circuit, card)
    with pytest.raises(ValueError, match="unregistered"):
        evaluate(
            SimpleNamespace(circuit=circuit),
            None,
            "wind",
            "wander",
            ["normal"],
            32,
            17000,
            "a" * 40,
            speed_study=card,
        )
