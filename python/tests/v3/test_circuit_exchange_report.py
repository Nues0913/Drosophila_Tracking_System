"""Counterfactual contrasts count independent seeds rather than arm rows."""

import numpy as np
import pytest

from scripts.v3.circuit_exchange import ARMS
from scripts.v3.circuit_exchange_report import check_profiles, contrast, report


def outcomes(wins):
    return [
        dict(
            world="wind",
            motion=motion,
            scenario="noise",
            episode_seed=seed,
            success=seed in victories,
            collision=False,
            contact="none",
        )
        for motion, victories in zip(("wander", "curved"), wins, strict=True)
        for seed in range(4)
    ]


def test_difference_of_differences_is_clustered_by_seed():
    groups = {
        "parent": outcomes([[], []]),
        "coefficient": outcomes([[0], [0]]),
        "core": outcomes([[], []]),
        "both": outcomes([[0, 1], [0, 2]]),
    }
    draws = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]])
    result = contrast(groups, ARMS, draws)
    assert result["simple"]["core->both"]["success_pp"] == 50
    assert result["simple"]["parent->coefficient"]["success_pp"] == 25
    assert result["interaction"]["success"]["interaction_pp"] == 25
    assert result["interaction"]["success"]["descriptive_95_pp"] == [0, 50]
    assert result["interaction"]["collision"]["interaction_pp"] == 0
    groups["both"].reverse()
    with pytest.raises(ValueError):
        contrast(groups, ARMS, draws)


def test_reject_unpaired_coefficient_and_missing_world():
    arms = {
        name: dict(core=i // 2, frozen=i % 2, speed=[0.1, i % 2], artifact=name)
        for i, name in enumerate(ARMS)
    }
    check_profiles(arms, ARMS)
    arms["both"]["speed"][0] = 2
    with pytest.raises(ValueError):
        check_profiles(arms, ARMS)
    with pytest.raises(ValueError):
        report([])
