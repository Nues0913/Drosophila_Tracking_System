"""Keep the held-out grid and analysis-only interventions separate from training."""

from types import SimpleNamespace

import pytest
import torch

from scripts.v3 import fixed_eval as e


def test_disjoint_cohorts_and_same_episode_ids():
    all_ids = set()
    for cohort, base in (
        ("formal", 1382000000),
        ("deployment", 1383000000),
        ("intervention", 1384000000),
    ):
        for seed in range(1, 6):
            batch = e.episode_seeds(seed, cohort)
            assert batch == list(range(base + seed * 100000, base + seed * 100000 + 100))
            assert all_ids.isdisjoint(batch)
            all_ids.update(batch)
    with pytest.raises(ValueError):
        e.episode_seeds(1, "development")
    assert len(all_ids) == 1500


@pytest.mark.parametrize("seed", [True, 1.0, -1, 0, 6])
def test_training_seed_validation(seed):
    with pytest.raises(ValueError):
        e.episode_seeds(seed)


def test_distinct_intervention_baselines():
    for v in (*e.PARENT, *e.CONTROLS):
        for world in ("wind", "v1compat"):
            runs = e.experiments(v, world)
            assert runs["main"] == ("normal", "occlusion", "noise", "conflict")
            assert runs["speed_clamp"] == ("normal",)
            assert (set(runs) - {"main", "speed_clamp"}) == (
                set(e.E1) if v in ("VO3", "GRU2") and world == "wind" else set()
            )
            assert all(runs[k] == ("occlusion",) for k in e.E1 if k in runs)
    with pytest.raises(ValueError):
        e.experiments("old-gru", "wind")


class Toy:
    def reset(self, batch, device):
        pass

    def act(self, obs, reset_mask):
        return obs["odor"]


def test_swap_window_action_speed_and_reset():
    toy = Toy()
    sample = dict(odor=torch.tensor([[0.3, 0.8]]))
    swap = e.intervention(toy, "swap_odor", None)
    swap.reset(1, "cpu")
    for i in range(761):
        assert torch.equal(
            swap.act(sample, None), sample["odor"].flip(-1) if 160 <= i < 760 else sample["odor"]
        )
    assert torch.equal(swap.act(sample, torch.tensor([True])), sample["odor"])
    speed = e.intervention(toy, "speed_clamp", None)
    assert speed.act(sample, None).tolist()[0] == pytest.approx([0.2, 0.8])
    assert sample["odor"].tolist()[0] == pytest.approx([0.3, 0.8])
    assert e.intervention(toy, "occlusion_baseline", None) is toy
    with pytest.raises(ValueError):
        e.intervention(toy, "turn", None)


def test_collision_censors_heading_and_keeps_zero_duration_missing():
    rows = [
        dict(scenario="occlusion", steps=110, contact="wall", collision=True, success=False),
        dict(
            scenario="occlusion",
            steps=1200,
            contact="none",
            collision=False,
            success=False,
            within_distance_fraction=0.70,
            tracking_fraction=0.5,
        ),
    ]
    data = dict(
        d=torch.ones(2, 1200), bearing=torch.zeros(2, 1200), command=torch.zeros(2, 1200, 2)
    )
    data["d"][1, 190:220] = 2.1
    data["bearing"][1, 160:170] = 1
    data["command"][:, :, 0] = 0.25
    result = SimpleNamespace(
        snapshot_xy=[[1, 2], [2, 1]],
        speed_distance={"aligned_sxy": [0.0, 10.0]},
        occlusion_phases={"during_tracking_fraction": [float("nan"), 0.8]},
    )
    e.augment(rows, result, data, "main")
    a, b = rows
    assert (
        a["outcome"] == "wall" and a["during_tracking_fraction"] is None and a["far_steps"] is None
    )
    assert a["snapshot_xy"] is None and a["occluded_speed"]["n"] == 0
    assert b["outcome"] == "too_far" and b["far_steps"] == 360 and b["angular_miss_steps"] == 240
    assert b["yaw"]["back_before_far4"]
    assert b["aligned_distant_speed"] == dict(n=30, total=7.5)
    assert b["occluded_speed"] == dict(n=600, total=150.0)
    assert "NaN" not in e.json_line(rows)


def test_exact_endpoint_and_pair_binding(monkeypatch):
    cfg = e.registration()
    monkeypatch.setattr(e, "check_training_endpoint", lambda c: None)
    identity = dict(
        variant="VO2",
        seed=1,
        config={"wave2": {"arm": "conflict"}},
        world_version=cfg["world_version"],
        frozen_version=cfg["frozen_version"],
    )
    card = dict(
        identity=identity,
        step=306,
        env_steps=10027008,
        critic_steps=9792,
        actor_steps=9152,
        checkpoint=cfg["pilot_checkpoint"],
        dynamics=cfg["pilot_dynamics"],
    )
    e.validate_card(card, "VO2", 1, None)
    for change in (
        dict(step=288),
        dict(actor_steps=0),
        dict(checkpoint="1" * 64),
        dict(dynamics="2" * 64),
    ):
        with pytest.raises(ValueError):
            e.validate_card(dict(card, **change), "VO2", 1, None)
    identity.update(variant="V2", matched_main={"model_card": "5" * 64})
    with pytest.raises(ValueError):
        e.validate_card(card, "V2", 1, None)
    with pytest.raises(ValueError):
        e.validate_card(card, "V2", 1, {"model_card": "6" * 64})
    with pytest.raises(ValueError):
        e.validate_card(card, "V2", 2, identity["matched_main"])
    e.validate_card(card, "V2", 1, identity["matched_main"])
