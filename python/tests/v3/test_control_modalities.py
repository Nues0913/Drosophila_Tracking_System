"""Modality control qualification is specific to an independently trained parent."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from flytrack_v3.control_modalities import (
    MODALITIES,
    mask_observations,
    restrictions,
    validate_mask,
)
from flytrack_v3.ppo_wave2 import turn_events
from test_circuit_gate import budget_inputs
from test_paired_recipes import main_record

from scripts.v3.circuit_gate import check_rounds
from scripts.v3.circuit_ppo import anchor_identity, parameters, structural_recipe
from scripts.v3.fixed_train import Trial


@pytest.mark.parametrize("parent", MODALITIES)
def test_zero_unavailable_channels(parent):
    obs = dict(
        vision=torch.rand(5, 2, 64),
        wind=torch.rand(5, 2),
        odor=torch.rand(5, 2),
        valid=torch.ones(5, 4),
    )
    before = deepcopy(obs)
    masked = mask_observations(obs, parent)
    for k in obs:
        assert torch.equal(before[k], obs[k])
    for name in ("vision", "odor", "wind"):
        if (name == "vision") == (parent == "V2"):
            assert torch.equal(masked[name], obs[name])
        else:
            assert not torch.count_nonzero(masked[name])
    assert (
        masked["valid"].bool().tolist()
        == [restrictions(parent)["modality_control"]["valid_channels"]] * 5
    )
    assert mask_observations(obs, "RW2") is obs
    s = dict(
        code=torch.zeros(5, 10, 298),
        chemical=torch.zeros(5, 10, 6),
        raw_odor=torch.zeros(5, 10, 2),
        odor_valid=torch.zeros(5, 10),
        case=torch.zeros(5, 10, dtype=torch.uint8),
        case_pair=torch.zeros(5, 10, dtype=torch.uint8),
    )
    validate_mask(s, parent)
    s["code"][2, 2, -2 if parent == "V2" else -4] = 1
    with pytest.raises(ValueError):
        validate_mask(s, parent)


def test_no_chemical_supervision_when_vision_only():
    code = torch.zeros(3, 8, 298)
    group = torch.full((3, 8), 3, dtype=torch.uint8)
    conflict, regained = turn_events(code, group, torch.zeros_like(group, dtype=torch.bool))
    assert not conflict.any() and not regained.any()


@pytest.mark.parametrize("parent", MODALITIES)
def test_stage_one_control_requires_every_mask_receipt(parent):
    circuit, cards, collections = budget_inputs(parent, 2)
    with pytest.raises(ValueError):
        check_rounds(circuit, cards, collections)
    for m in collections:
        m.update(restrictions(parent))
    for c in cards:
        c["identity"].update(restrictions(parent))
    proof = check_rounds(circuit, cards, collections)
    assert proof["variant"] == parent
    collections[7]["modality_control"]["valid_channels"].reverse()
    with pytest.raises(ValueError):
        check_rounds(circuit, cards, collections)


@pytest.mark.parametrize("parent", MODALITIES)
@pytest.mark.parametrize("seed", [1, 5])
def test_pairing_forbids_cross_seed_substitution(parent, seed):
    cmd = Trial(Path("."), Path("models"), "a" * 40, parent, seed, Path("matched"))
    opts = cmd.ppo_args(None)
    assert opts.anchor == "modality-parent"
    assert opts.expect_recipe == "conflict" and opts.wave2 is None
    assert anchor_identity(opts.anchor, parent, "base", "fit")["dynamics"] == "base"
    base = parameters(256, 306)
    config = structural_recipe(base, opts, main_record(base, seed, True))
    assert config["wave2"]["arm"] == "conflict" and "start" not in config["wave2"]
    with pytest.raises(ValueError):
        structural_recipe(base, opts, main_record(base, 3, True))
    with pytest.raises(ValueError):
        structural_recipe(base, opts, main_record(base, seed, False))
    with pytest.raises(ValueError):
        anchor_identity("structural-parent", parent, "a", "b")
