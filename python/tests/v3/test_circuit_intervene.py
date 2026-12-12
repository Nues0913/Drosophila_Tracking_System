"""Fixtures for pair eligibility and separating central and sensory state."""

import pytest
import torch
from flytrack_v2.model.sensory import SensoryState

from scripts.v3.circuit_intervene import (
    MEMORY,
    ONSET,
    PAIR,
    evaluate_pairs,
    identical_inputs,
    replicate,
    reset_parts,
)


def test_physiological_pulses_are_independent_and_bilateral():
    keys = PAIR + MEMORY
    n, k = 2, len(keys)
    intact = SensoryState(torch.ones(3, n * 2), torch.ones(n, 2, 2))
    voltage = torch.ones(n, 7)
    initial = (
        SensoryState(torch.zeros_like(intact.frontend), torch.zeros_like(intact.odor_K)),
        torch.zeros_like(voltage),
    )
    sensory, v = replicate(intact, voltage, k)
    reset_parts(sensory, v, initial, keys, n)
    assert intact.frontend.all() and intact.odor_K.all() and voltage.all()
    expected = {
        "intact": (1, 1, 1),
        "sham": (1, 1, 1),
        "reset_core": (1, 1, 0),
        "reset_frontend": (0, 1, 1),
        "reset_orn": (1, 0, 1),
        "reset_sensory": (0, 0, 1),
        "reset_all": (0, 0, 0),
    }
    for i, key in enumerate(keys):
        eye, orn, core = expected[key]
        assert (sensory.frontend[:, 2 * n * i : 2 * n * (i + 1)] == eye).all()
        assert (sensory.odor_K[n * i : n * (i + 1)] == orn).all()
        assert (v[n * i : n * (i + 1)] == core).all()


def test_history_check_does_not_ignore_any_live_row():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).repeat(3, 1)
    live = torch.ones(2, dtype=torch.bool)
    assert identical_inputs(x, live, 2)
    assert identical_inputs(live.repeat(3), live, 2)
    x[4, 1] = 5
    assert not identical_inputs(x, live, 2)
    live[0] = False
    assert identical_inputs(x, live, 2)


def paired_fixture():
    r = dict(
        episode_seed=22,
        scenario="normal",
        success=True,
        collision=False,
        tracking_fraction=1.0,
        contact="none",
    )
    records = [r.copy() for _ in range(3)]
    data = {k: torch.ones(3, ONSET + 2, 1) for k in ("command", "x", "tracked", "contact")}
    data["live"] = torch.ones(3, ONSET + 2, dtype=torch.bool)
    return records, data, torch.zeros(3, 2), PAIR + ("reset_core",), [22]


def test_paired_outcomes_preserve_denominators_and_drop_bad_shams():
    records, data, xy, keys, episodes = paired_fixture()
    data["command"][2, ONSET] = 0
    records[2]["success"] = False
    audit = evaluate_pairs(records, data, xy, keys, episodes)
    assert audit["effects"]["reset_core"]["paired_loss"] == 1
    assert audit["effects"]["reset_core"]["intervention_fraction"] == pytest.approx(2 / 600)
    assert records[2]["onset_separation_m"] == 0
    for case in ("mismatch", "sham", "prefix", "order"):
        args = paired_fixture()
        if case == "mismatch":
            args[2][2, 0] = 0.011
        elif case == "sham":
            args[1]["x"][1, ONSET] = 0
        elif case == "prefix":
            args[1]["command"][2, ONSET - 1] = 0
        else:
            args[0][1]["episode_seed"] = 88
        with pytest.raises(ValueError):
            evaluate_pairs(*args)
