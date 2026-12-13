"""Collector must not bypass the fixed simulator or accept contaminated snapshots."""

import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.model.sensory import SensoryState
from flytrack_v2.train.config import ROOT
from flytrack_v2.train.ppo import PPOCollector as FrozenCollector
from flytrack_v3.ppo_likelihood import applied_spec
from flytrack_v3.ppo_world import PPOCollector, verify_worlds
from flytrack_v3.world import WORLD_VERSION, V3World

from scripts.v3.circuit_ppo import parameters


class Initial:
    contract = SensorContractV2.from_json(ROOT / "configs/v2/sensor_contract.json")

    def initial_central_state(self, rows, device):
        return torch.zeros(rows, 3, device=device)

    def initial_sensory_state(self, rows, device):
        return SensoryState(
            torch.zeros(rows, 3, device=device), torch.zeros(rows, 2, 2, device=device)
        )


def test_only_v3_worlds_with_original_seed_namespaces_and_valid_restart():
    cfg = parameters(20, 41)
    cfg["applied_ratio"] = applied_spec()
    args = Initial(), Initial(), cfg, 3107, torch.device("cpu")
    old = FrozenCollector(*args)
    new = PPOCollector(*args)
    assert len(new.worlds) == 4 and all(isinstance(w, V3World) for w in new.worlds)
    assert torch.equal(old.tags, new.tags)
    assert torch.equal(old._first_reset_steps, new._first_reset_steps)
    assert torch.equal(old.sample_rng.get_state(), new.sample_rng.get_state())
    for a, b in zip(old.worlds, new.worlds, strict=True):
        assert torch.equal(a._state["seed"], b._state["seed"])
    saved = new.checkpoint()
    assert saved["world_version"] == WORLD_VERSION
    new.restore(saved)
    new.applied_previous[1, 0] = 0.1
    assert not saved["applied_previous"].any()
    with pytest.raises(ValueError, match="applied-action boundary"):
        new.restore(dict(saved, applied_previous=new.applied_previous))
    with pytest.raises(ValueError, match="audit only"):
        new.restore(old.checkpoint())


@pytest.mark.parametrize("invalid", [float("inf"), -float("inf"), float("nan")])
def test_malformed_state_cannot_be_relabelled(invalid):
    state = {k: torch.zeros((2, 2)) for k in ("puff_xy", "puff_age", "action", "vision")}
    world = {"state": state}
    saved = dict(world_version=WORLD_VERSION, worlds=[world] * 4)
    verify_worlds(saved)
    state["puff_xy"][0, 1] = invalid
    with pytest.raises(ValueError, match="puff_xy"):
        verify_worlds(saved)
