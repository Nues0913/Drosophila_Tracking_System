"""Additional offline checks for long-horizon accounting and the held-out offset."""

import pytest
import torch
from flytrack_v3 import ppo_wave as wave

from scripts.v3.circuit_world import episode_numbers, settings
from scripts.v3.wave1_eval import PANELS
from scripts.v3.wave1_verify import measurements, permutations, warm_deltas


def test_fresh_panel():
    cfg = settings()[0]
    assert tuple(PANELS) == (1000, 25000, 47000, 76300)
    assert len(PANELS[25000]) == 2
    assert PANELS[wave.HOLDOUT] == PANELS[1000] == PANELS[47000]
    assert sum(map(len, PANELS.values())) * 256 == 3584
    blocks = [set(episode_numbers(cfg, "development", 1, k, 64)) for k in PANELS]
    assert len(set().union(*blocks)) == 4 * 64
    assert blocks[-1] == set(range(1220176300, 1220176364))


def test_replay_counts_actual_permutations_and_keeps_sampling_separate():
    hist = [dict(epochs_run=4.0)] * 20
    actor = {k: torch.ones(3) for k in ("weights", "sample_rng", "mix_rng")}
    a = dict(actor, update_rng=permutations(hist))
    b = dict(actor, update_rng=permutations(hist[:5]))
    assert not warm_deltas(a, b)["update_rng"]["same"]
    with pytest.raises(ValueError, match="randomness"):
        warm_deltas(a, dict(b, sample_rng=torch.zeros(3)))


def test_advisor_means_are_weighted_over_supported_steps():
    rows = [{}] * 20 + [
        {
            **{
                "advisor_" + k: 1.0
                for k in ("policy", "turn", "speed", "turn_error", "speed_error")
            },
            "advisor_speed_support": n,
            "advisor_turn_support": n,
            "advisor_aligned_n": n,
            "advisor_aligned_weight": v,
            "advisor_conflict_n": 0,
            "advisor_conflict_weight": 0.0,
        }
        for n, v in [(2, 1.5), (8, 1.0)]
    ]
    m = measurements("advisor", rows)
    assert m["aligned"] == dict(n=10, mean_weight=1.1)
    assert m["conflict"] == dict(n=0, mean_weight=None)
    assert m["support"] == dict(speed=10, turn=10)


def test_common_support_ignores_post_contact_padding_and_preserves_projection():
    import numpy as np

    from scripts.v3.wave1_report import common_deltas

    def trace(live, angle, v):
        action = np.array([[[v, 0.0], [0.4, 1.0], [0.5, 0.0]]])
        return dict(
            live=np.array([live], bool),
            bearing=np.array([[angle, 0.0, 1.5]]),
            applied=action,
            command=action,
            outward=np.zeros((1, 3)),
        )

    base = trace([1, 1, 1], np.pi / 3, 0.2)
    changed = trace([1, 0, 0], 0.0, 0.25)
    d = common_deltas(base, changed)
    assert d["steps"] == d["candidate_steps"] == 1 and d["reference_steps"] == 3
    assert d["delta"]["abs_deg"] == pytest.approx(-60)
    assert d["delta"]["outside45"] == -1
    assert d["closing"]["speed"] == pytest.approx(0.0375)
    assert d["closing"]["heading"] == pytest.approx(0.1125)
    assert d["closing"]["net"] == pytest.approx(0.15)
    with pytest.raises(ValueError, match="no common window"):
        common_deltas(base, trace([0, 0, 0], 0.0, 0.0))
    with pytest.raises(ValueError, match="misaligned window"):
        common_deltas(base, trace([1], 0.0, 0.0))
