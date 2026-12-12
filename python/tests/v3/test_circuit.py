"""Mechanistic constraints independent of optional large V2 artifacts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v3.circuit import (
    PLASTIC,
    SPEED,
    STEER,
    Circuit,
    changes,
    dn_matrices,
    fingerprint,
    frozen_fingerprint,
    install,
    load_circuit,
    observations,
)
from torch import nn

from scripts.v3.circuit_audit import REGISTRY, decode
from scripts.v3.circuit_world import episode_numbers, settings, summary


def motor():
    order = np.random.default_rng(195).permutation(10)
    ids = np.array([v for pair in STEER.values() for v in pair])
    return SimpleNamespace(
        node_ids=ids[order],
        type_names=np.array(list(STEER)),
        type_index=np.repeat(np.arange(5), 2)[order],
        side=np.tile([-1, 1], 5)[order],
    )


def test_bilateral_motor_formula_is_independent_of_node_order():
    g = motor()
    nodes = np.arange(10)
    turn, speed = dn_matrices(g, nodes)
    assert torch.equal(turn.abs().sum(0), torch.full((5,), 2.0))
    assert torch.equal(turn.sum(0), torch.zeros(5))
    assert torch.equal(speed.sum(0), torch.full((2,), 2.0))
    d = SimpleNamespace(
        node_indices=torch.from_numpy(nodes),
        rate_mean=torch.zeros(10),
        rate_scale=torch.ones(10),
        turn_bias=torch.tensor(0.2),
        speed_bias=torch.tensor(-0.4),
        steer_types=tuple(STEER),
        speed_types=SPEED,
        speed_weight=torch.tensor([0.35, -0.9]),
        steer_weight=torch.linspace(-0.7, 1.0, 5),
    )
    rates = torch.eye(10)
    expected = torch.stack(
        (
            0.5 * torch.sigmoid((rates @ speed) @ d.speed_weight + d.speed_bias),
            1.5 * torch.tanh((rates @ turn) @ d.steer_weight + d.turn_bias),
        ),
        dim=1,
    )
    torch.testing.assert_close(decode(SimpleNamespace(graph=g, readout=d), rates).float(), expected)
    g.side[3] *= -1
    with pytest.raises(ValueError, match="side"):
        dn_matrices(g, nodes)
    with pytest.raises(ValueError, match="ten"):
        dn_matrices(g, nodes[:-1])


@pytest.mark.parametrize("variant", ["GRU2", "GRU3", "RW2", "ER2", "VO3"])
def test_unregistered_or_control_cannot_be_principal_actor(tmp_path, variant):
    with pytest.raises(ValueError, match="registered circuit"):
        load_circuit(tmp_path, REGISTRY, variant, 1)
    with pytest.raises(ValueError, match="connectome actor"):
        Circuit(nn.GRU(8, 8))


def test_no_truth_and_explicitly_absent_wind():
    c = SensorContractV2()
    obs = dict(vision=torch.zeros(2, 2, 721), odor=torch.zeros(2, 2), valid=torch.ones(2, 3))
    fixed = observations(obs, c)
    assert set(obs) == {"vision", "odor", "valid"}
    assert not fixed["wind"].count_nonzero() and not fixed["valid"][:, 3].count_nonzero()
    for key in ("agent_pose", "target_pose", "distance", "bearing", "features", "previous_action"):
        with pytest.raises(ValueError, match="keys"):
            observations(dict(fixed, **{key: torch.ones(2)}), c)
    with pytest.raises(ValueError):
        observations(dict(fixed, valid=obs["valid"]), c)


def test_update_rejects_readout_and_nonfinite_weights_atomically():
    policy = nn.Module()
    policy.core = nn.Module()
    for key in PLASTIC:
        setattr(policy.core, key.split(".")[-1], nn.Parameter(torch.arange(3.0)))
    policy.readout = nn.Linear(3, 2)
    saved = changes(policy)
    frozen = frozen_fingerprint(policy)
    with pytest.raises(ValueError, match="unexpected"):
        install(policy, dict(saved, **{"readout.bias": torch.ones(2)}))
    bad = {k: x + 1 for k, x in saved.items()}
    bad[PLASTIC[-1]][0] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        install(policy, bad)
    assert fingerprint(changes(policy)) == fingerprint(saved)
    install(policy, {k: x + 1 for k, x in saved.items()})
    assert fingerprint(changes(policy)) != fingerprint(saved)
    assert frozen == frozen_fingerprint(policy)


def test_circuit_dev_partitions_do_not_accept_formal_seeds():
    cfg, _ = settings()
    sequences = [
        set(episode_numbers(cfg, part, s, 0, 100))
        for s in cfg["train_seeds"]
        for part in ("collect", "development", "mechanism")
    ]
    assert len(set().union(*sequences)) == 1500
    with pytest.raises(ValueError):
        episode_numbers(cfg, "formal", 1, 0, 3)
    with pytest.raises(ValueError):
        episode_numbers(cfg, "development", 2, cfg["episode_seeds"]["stride"] - 2, 3)
    a = summary(
        [
            dict(
                scenario="occlusion",
                success=False,
                collision=True,
                contact="target",
                tracking_fraction=0.5,
                fixed_window_tracking=0.25,
            )
        ]
    )
    assert a["occlusion"] == dict(
        n=1, success=0, collision=1, miss=0, contact={"target": 1}, tracked=0.5, fixed=0.25
    )
