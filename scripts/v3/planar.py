"""Deterministic single-actor reference for paired ROS 2 deployment.

Use the planar layout, blackout, corruption streams and sensor model of the
Gazebo contract. The held-out GPU matrix uses its own world implementation.
Never forward the simulator's info dictionary to a policy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from flytrack_core.metrics import EpisodeMetrics
from flytrack_sim.env import FlyTrackEnv
from flytrack_v2.world.wind import WindConfig
from flytrack_v3.compact import prepare_runtime
from flytrack_v3.portable import load_bundle
from flytrack_v3.train import sha256

from scripts.v3.deployment_r2 import VIEWS
from scripts.v3.registry import ROOT, write_new

WORLD = ROOT / "ros2_ws/src/flytrack_world"
sys.path.insert(0, str(WORLD))
try:
    from flytrack_world.wind_field import WindPlume, wind_dropped, wind_rng
finally:
    sys.path.pop(0)

CONFIGS = {"curved": "evaluate.yaml", "wander": "evaluate_wander.yaml"}


class WindReference(FlyTrackEnv):
    """The same numpy wind and independent antenna noise and loss as the ROS world."""

    def __init__(self, contract, **kwargs):
        super().__init__(contract=contract, **kwargs)
        if not self.sensing or contract.wind_hz != contract.odor_hz:
            raise ValueError("wind requires active synchronous chemical sensing")
        self.observation_space = gym.spaces.Dict(
            {
                **self.observation_space.spaces,
                "valid": gym.spaces.Box(0.0, 1.0, (4,), np.float32),
                "wind": gym.spaces.Box(-np.inf, np.inf, (2,), np.float32),
            }
        )

    def _acquire_odor(self):
        if self.time_s == 0:
            seed = self._episode_seed
            self.plume = WindPlume(
                WindConfig(), sources=2 if self.scenario_spec.name == "conflict" else 1, seed=seed
            )
            self.plume.advance(0, self._source_positions)
            self._wind_rng = wind_rng(seed)
            self._wind_stamp = -math.inf
            self._wind = np.zeros(2, np.float32)
        super()._acquire_odor()
        reading = self.plume.antenna_reading(
            self.agent_pose[2], self.contract.antenna_angle_deg, self.contract.wind_reference_m_s
        )
        prob = self.scenario_spec.corruption_at(self.time_s).odor_dropout
        if not wind_dropped(self._wind_rng, prob):
            self._wind = reading
            self._wind_stamp = self.time_s

    def _observation(self):
        obs = super()._observation()
        recent = self.time_s - self._wind_stamp <= self.contract.watchdog_s
        obs["valid"] = np.append(obs["valid"], np.float32(recent))
        obs["wind"] = self._wind.copy() if recent else np.zeros(2, np.float32)
        return obs


def make_world(contract, world, motion, scenario, seconds=60):
    if (
        world not in ("v1compat", "wind")
        or motion not in CONFIGS
        or scenario not in ("normal", "occlusion", "noise", "conflict")
        or not 0 < seconds <= 60
    ):
        raise ValueError("invalid deployment conditions")
    source = ROOT / "configs/train" / CONFIGS[motion]
    cfg = yaml.safe_load(source.read_text())
    parameters = yaml.safe_load((ROOT / cfg["scenario_configs"][scenario]).read_text())
    if (
        parameters.pop("name") != scenario
        or cfg["env"]["target_motion"] != motion
        or contract.control_dt != 0.05
        or contract.watchdog_s != 0.2
    ):
        raise ValueError("wrong configuration")
    environment = WindReference if world == "wind" else FlyTrackEnv
    options = dict(cfg["env"], episode_seconds=seconds)
    return environment(contract=contract, scenario=scenario, scenario_config=parameters, **options)


def contact(env):
    xy = env.agent_pose[:2]
    radius = env.agent_radius_m
    wall = np.any(xy < env.walls[:2] + radius) or np.any(xy > env.walls[2:] - radius)
    target = np.linalg.norm(xy - env.target_pose[:2]) <= radius + env.target_radius_m
    if env.obstacles or bool(target or wall) != env.collision:
        raise ValueError("contact class inconsistent with terminal physics")
    return ("none", "target", "wall", "both")[int(target) + 2 * int(wall)]


def tensors(obs):
    if set(obs) not in ({"vision", "odor", "valid"}, {"vision", "odor", "wind", "valid"}):
        raise ValueError("unexpected policy channel")
    return {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs.items()}


@torch.inference_mode()
def rollout(policy, env, seed):
    obs, _ = env.reset(seed=seed)
    state = policy.initial_state(1, "cpu")
    metrics = EpisodeMetrics(env.contract.control_dt, 2.0, 0.8, 45.0)
    armed = False
    while True:
        # Use the same initial freshness barrier and loss behavior as PolicyRuntime.
        armed = armed or bool(obs["valid"].all())
        command = np.zeros(2, np.float32)
        if armed:
            action, state, _ = policy(tensors(obs), state)
            if obs["valid"].any():
                command = action[0].numpy()
        obs, _, terminated, truncated, info = env.step(command)
        metrics.append(
            info["target_distance_m"],
            info["target_bearing_rad"],
            info["applied_action"][1],
            info["collision"],
            info["occluded"],
            info["time_s"],
            None,
        )
        if terminated or truncated:
            break
    result = {k: None if not math.isfinite(v) else v for k, v in metrics.result().items()}
    expected = math.ceil(env.episode_seconds / env.contract.control_dt)
    for key, label in (
        ("tracked_fraction", "tracked_samples"),
        ("within_distance_fraction", "within_distance_samples"),
    ):
        result[label] = round(result[key] * result["samples"])
        result[key] = result[label] / expected
    result["success"] = float(not info["collision"] and result["tracked_fraction"] >= 0.8)
    return dict(
        result,
        scoring_samples=expected,
        environment_seed=seed,
        duration_s=env.episode_seconds,
        elapsed_s=info["time_s"],
        contact=contact(env),
        reason="collision" if info["collision"] else "scenario_complete",
    )


def run(artifact, out, world, motion, scenario, base, episodes, compact=None, seconds=60):
    torch.set_num_threads(1)
    policy, contract, card = load_bundle(artifact)
    if compact:
        policy = prepare_runtime(policy, compact)
    if episodes < 1 or base < 0:
        raise ValueError("invalid sample block")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    common = dict(
        occlusion_view=VIEWS["planar"],
        schema_version=card["schema_version"],
        world_version=card["world_version"],
        world=world,
        target_motion=motion,
        scenario=scenario,
        variant=card["variant"],
        seed=card["provenance"]["train_seed"],
        model_card_sha256=sha256(Path(artifact) / "model_card.json"),
    )
    env = make_world(contract, world, motion, scenario, seconds)
    started = time.monotonic()
    path = out / "episodes.jsonl"
    try:
        with path.open("x", buffering=1) as f:
            for i in range(episodes):
                row = dict(common, episode_id=i, **rollout(policy, env, base + i))
                f.write(json.dumps(row, allow_nan=False) + "\n")
                print(
                    "PLANAR",
                    world,
                    motion,
                    scenario,
                    base + i,
                    row["success"],
                    row["contact"],
                    row["samples"],
                    flush=True,
                )
    finally:
        env.close()
    write_new(
        out / "manifest.json",
        dict(
            common,
            base=base,
            count=episodes,
            seconds=seconds,
            wall_s=time.monotonic() - started,
            implementation=sha256(__file__),
            wind=sha256(WORLD / "flytrack_world/wind_field.py"),
            compact=sha256(compact) if compact else None,
            episodes=sha256(path),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--world", choices=["wind", "v1compat"], required=True)
    parser.add_argument("--motion", choices=sorted(CONFIGS), required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--base", type=int, required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--compact", type=Path)
    parser.add_argument("--seconds", type=float, default=60)
    run(**vars(parser.parse_args()))
