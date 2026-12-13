"""Matched controls cannot create more independent treatment episodes."""

import numpy as np
import pytest
from flytrack_core.contracts import file_sha256
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_specificity import LESIONS, SEEDS, matched, summarize, verify_rows
from scripts.v3.circuit_world import DEV


def example():
    keys = ["intact", "sham", *[k for x in LESIONS for k in (x, *matched(x))]]
    rows = [
        dict(
            episode_seed=i,
            scenario="normal",
            intervention=k,
            train_seed=1,
            world="wind",
            motion="wander",
            artifact_sha256="model",
            commit="revision",
            intervention_fraction=i / 600,
            intervention_tracked=i,
            live_at_onset=True,
        )
        for k in keys
        for i in [2, 3]
    ]
    descriptions = {}
    for lesion in LESIONS:
        for i, key in enumerate((lesion, *matched(lesion))):
            ids = [2 * i, 2 * i + 1]
            if lesion.startswith("silence/"):
                descriptions[key] = dict(cells=ids)
            else:
                descriptions[key] = dict(
                    slots=ids,
                    loop=dict(
                        selected_seeds=list(SEEDS),
                        distinct_controls=3,
                        repeated_controls=0,
                        missing_controls=0,
                    ),
                )
    meta = dict(
        n=2,
        first_episode=2,
        split="mechanism",
        world_version=WORLD_VERSION,
        protocol=file_sha256(DEV),
        scenario="normal",
        seed=1,
        world="wind",
        motion="wander",
        dynamics="model",
        revision="revision",
        window_steps=[160, 760],
        onset_max_distance_m=0.0,
        interventions=descriptions,
        effects={k: dict(intervention_fraction=2.5 / 600) for k in keys},
    )
    return rows, meta


def test_old_world_cannot_supply_new_causal_evidence():
    rows, meta = example()
    del meta["world_version"]
    with pytest.raises(ValueError, match="pairing"):
        verify_rows(rows, meta)


@pytest.mark.parametrize("lesion,field", [("silence/PFL3", "cells"), ("feedback/PFNa", "slots")])
def test_three_seed_labels_require_three_distinct_physical_controls(lesion, field):
    rows, meta = example()
    descriptions = meta["interventions"]
    first, second, third = matched(lesion)
    descriptions[second][field] = descriptions[first][field][::-1]
    with pytest.raises(ValueError, match="three distinct"):
        verify_rows(rows, meta)
    del descriptions[third]
    with pytest.raises(ValueError, match="missing"):
        verify_rows(rows, meta)


def test_feedback_shortage_report_disqualifies_three_control_estimator():
    rows, meta = example()
    meta["interventions"]["feedback/PFNa"]["loop"]["missing_controls"] = 1
    with pytest.raises(ValueError, match="incomplete feedback"):
        verify_rows(rows, meta)


def test_requires_matching_ids_clock_and_sham():
    rows, meta = example()
    arms = verify_rows(rows[::-1], meta)
    np.testing.assert_array_equal(arms["intact"], [2 / 600, 3 / 600])
    with pytest.raises(ValueError):
        verify_rows(rows[:-1] + [rows[1]], meta)
    with pytest.raises(ValueError):
        verify_rows(rows, dict(meta, window_steps=[159, 759]))
    rows[2]["episode_seed"], rows[3]["episode_seed"] = 3, 2
    with pytest.raises(ValueError, match="sham"):
        verify_rows(rows, meta)


def test_controls_are_averaged_within_episode_before_contrast():
    hidden = verify_rows(*example())
    visible = verify_rows(*example())
    key = LESIONS[0]
    hidden[key] = np.array([0.0, 0.2])
    visible[key] = np.array([0.5, 0.5])
    for i, k in enumerate(matched(key)):
        hidden[k] = np.array([i / 10.0, 0.3 + i / 10.0])
        visible[k] = np.array([0.5, 0.5])
    out = summarize(hidden, visible, np.array([[0, 1], [1, 0]]))
    assert out[key]["difference"]["mean"] == pytest.approx(-0.15)
    assert out[key]["difference"]["worse"] == 2
    assert out[LESIONS[1]]["difference"]["interval"] == [0.0, 0.0]
    assert out[LESIONS[1]]["occlusion"]["better"] == 0
    assert out[LESIONS[1]]["occlusion"]["worse"] == 0
