import numpy as np
import pytest
import torch
from flytrack_train.config import make_env, read_config
from flytrack_v2.contracts import SensorContractV2

from scripts.v3 import planar
from scripts.v3.registry import ROOT


@pytest.fixture
def contract():
    return SensorContractV2.from_json(ROOT / "configs/v2/sensor_contract.json")


@pytest.mark.parametrize(("motion", "scenario"), [("curved", "noise"), ("wander", "occlusion")])
def test_reference_matches_existing_2d_world(contract, motion, scenario):
    cfg = read_config(ROOT / "configs/train" / planar.CONFIGS[motion])
    a = make_env(cfg, contract, scenario=scenario)
    b = planar.make_world(contract, "v1compat", motion, scenario)
    for world in (a, b):
        world.reset(seed=143)
    for _ in range(5):
        va, vb = (env.step([0.15, 0.2]) for env in (a, b))
        assert va[1:4] == vb[1:4]
        assert set(vb[0]) == {"vision", "odor", "valid"}
        for k in va[0]:
            np.testing.assert_array_equal(va[0][k], vb[0][k])
    with pytest.raises(ValueError, match="unexpected"):
        planar.tensors(dict(vb[0], **vb[-1]))


def test_wind_hold_watchdog_and_reset_use_independent_episode_streams(contract, monkeypatch):
    env = planar.make_world(contract, "wind", "wander", "conflict")
    obs, info = env.reset(seed=10)
    assert env.observation_space.contains(obs)
    assert env._source_positions(0).shape == (2, 2)
    assert obs["valid"].shape == (4,) and obs["valid"][-1] == 1
    assert info["episode_seed"] == 10 and "privileged_state" not in planar.tensors(obs)
    expected = planar.WindPlume(planar.WindConfig(), sources=2, seed=10)
    np.testing.assert_array_equal(
        obs["wind"],
        expected.antenna_reading(
            info["agent_pose"][2], contract.antenna_angle_deg, contract.wind_reference_m_s
        ),
    )
    with monkeypatch.context() as m:
        m.setattr(planar, "wind_dropped", lambda *_: True)
        for i in range(5):
            current = env.step([0, 0])[0]
            if i < 3:
                np.testing.assert_array_equal(current["wind"], obs["wind"])
        np.testing.assert_array_equal(current["wind"], [0, 0])
        np.testing.assert_array_equal(current["valid"], [1, 1, 1, 0])
    replay, _ = env.reset(seed=10)
    for key in obs:
        np.testing.assert_array_equal(obs[key], replay[key])
    changed = env.reset(seed=11)[0]
    assert not np.array_equal(obs["wind"], changed["wind"])


def test_rollout_resets_actor_and_classifies_contact(contract):
    env = planar.make_world(contract, "wind", "curved", "normal", 0.2)

    class Observer:
        def initial_state(self, batch_size, device):
            return 0

        def __call__(self, obs, state):
            assert state < 4 and set(obs) == {"wind", "odor", "valid", "vision"}
            return torch.zeros(1, 2), state + 1, None

    first = planar.rollout(Observer(), env, 43)
    assert first == planar.rollout(Observer(), env, 43)
    assert first["samples"] == 4 and first["contact"] == "none"
    env.collision = True
    env.agent_pose[:2] = env.target_pose[:2]
    assert planar.contact(env) == "target"
    env.agent_pose[:2] = env.walls[:2]
    assert planar.contact(env) == "wall"
    env.target_pose = env.agent_pose.copy()
    assert planar.contact(env) == "both"


def test_blackout_preserves_valid_image_and_is_not_a_dropout(contract):
    env = planar.make_world(contract, "wind", "curved", "occlusion")
    env.reset(seed=43)
    for t, blackout in ((7.95, False), (8.0, True), (37.95, True), (38.0, False)):
        env.time_s = t
        env._acquire_vision()
        obs = env._observation()
        assert obs["valid"][:2].all()
        assert bool((obs["vision"] == 0).all()) == blackout


def test_planar_loss_stops_but_advances_after_activation(contract):
    steps = []
    inputs = []
    env = planar.make_world(contract, "v1compat", "curved", "normal", 0.2)
    reset, step = env.reset, env.step

    def reset_missing(seed):
        obs, info = reset(seed=seed)
        obs["valid"][:] = 0
        return obs, info

    def change(command):
        inputs.append(command.copy())
        obs, *rest = step(command)
        if len(inputs) == 2:
            obs["valid"][:] = 0
        return obs, *rest

    env.reset = reset_missing
    env.step = change

    class Observer:
        def initial_state(self, batch_size, device):
            return 0

        def __call__(self, obs, state):
            steps.append((state, bool(obs["valid"].any())))
            return torch.tensor([[0.25, 0.5]]), state + 1, None

    result = planar.rollout(Observer(), env, 43)
    assert steps == [(0, True), (1, False), (2, True)]
    assert [bool(x.any()) for x in inputs] == [False, True, False, True]
    assert result["scoring_samples"] == 4
