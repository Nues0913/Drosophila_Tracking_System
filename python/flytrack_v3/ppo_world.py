"""Use V3 physics for PPO without changing V2's trajectory or update code."""

import torch
from flytrack_v2.train.config import (
    MOTION_NAMES,
    ROOT,
    SCENARIO_NAMES,
    WORLD_NAMES,
    read_yaml,
    scenario_rows,
)
from flytrack_v2.train.data import EPISODE_SEED_BIT
from flytrack_v2.train.ppo import PPOCollector as ParentCollector
from flytrack_v2.world.teacher import OcclusionTeacher, PrivilegedTeacher
from flytrack_v2.world.wind import WindConfig

from . import ppo_wave2
from .control_modalities import mask_observations
from .world import WORLD_VERSION, V3World


def verify_worlds(saved):
    """Reject legacy states even if an enclosing card has been relabelled.

    Missing sensor stamps and censored reacquisition times have intentional
    sentinels. Plume coordinates and rendered pixels never do.
    """
    if saved.get("world_version") != WORLD_VERSION or len(saved["worlds"]) != 4:
        raise ValueError("expected four current V3 worlds, legacy checkpoints are audit only")
    for world in saved["worlds"]:
        state = world["state"]
        for name in ("puff_xy", "puff_age", "vision", "action"):
            value = state.get(name)
            if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
                raise ValueError(f"invalid V3 world state: {name}")


class PPOCollector(ParentCollector):
    """The frozen parent constructor hardcodes V1CompatWorld. Only initialise
    PPO's state here, keeping its four-instance ordering, seeds and reset schedule.
    """

    def _observations(self, parts):
        obs = super()._observations(parts)
        return mask_observations(obs, getattr(self.policy, "variant", None))

    def __init__(self, policy, teacher, config, seed, device):
        self.policy, self.device = policy, device
        width = config["envs_per_instance"]
        self.rows = width * len(WORLD_NAMES) * len(MOTION_NAMES)
        self.episode_seconds = config["episode_seconds"]
        self.mix_rng = torch.Generator(device=device).manual_seed(seed)
        scenarios = scenario_rows(config["scenarios"], width)
        specs = {k: read_yaml(ROOT / f"configs/scenarios/{k}.yaml") for k in SCENARIO_NAMES}
        self.worlds = []
        tags = []
        for i, world in enumerate(WORLD_NAMES):
            for j, motion in enumerate(MOTION_NAMES):
                env = V3World(
                    policy.contract,
                    width,
                    scenarios=scenarios,
                    options=dict(
                        target_motion=motion,
                        episode_seconds=self.episode_seconds,
                        plume_model=config["plume_model"],
                    ),
                    seed=seed,
                    device=device,
                    scenario_configs=specs,
                    wind=WindConfig(speed_m_s=config["wind_speed_m_s"])
                    if world == "wind"
                    else None,
                    env_index_offset=len(self.worlds) * width,
                    episode_seed_namespace=EPISODE_SEED_BIT,
                )
                self.worlds.append(env)
                tags.extend((i, j, SCENARIO_NAMES.index(name)) for name in scenarios)
        self.tags = torch.tensor(tags, dtype=torch.uint8)
        self.walls = self.worlds[0].walls
        if any(w.walls != self.walls for w in self.worlds):
            raise ValueError("PPO worlds must share arena walls")
        self.teacher = OcclusionTeacher(PrivilegedTeacher(policy.contract), walls=self.walls)
        self.speed_teacher_initial = self.teacher.initial_state(self.rows, device)
        self.teacher_state = self.speed_teacher_initial.clone()
        self.obs = self._observations([w.reset() for w in self.worlds])
        self.sensory = policy.initial_sensory_state(self.rows, device)
        self.central = policy.initial_central_state(self.rows, device)
        self._first_reset_steps = None
        if config.get("desync_first_episode", False):
            rng = torch.Generator().manual_seed(seed ^ 0xD35A)
            steps = torch.randint(
                self.worlds[0].max_steps, (len(self.worlds), width), generator=rng
            )
            self._set_first_resets(steps, torch.zeros_like(steps, dtype=torch.bool), 0)
        self.teacher_policy = teacher
        self.sample_rng = torch.Generator(device=device).manual_seed(seed ^ 0x9905)
        self.teacher_initial = teacher.initial_central_state(self.rows, device)
        self.teacher_central = self.teacher_initial.clone()
        self.v_max = policy.contract.v_max
        speed = config["occlusion_speed"]
        self.turn_on = config["occlusion_turn"]["coef"] > 0
        self.speed_on = speed["coef"] > 0 or self.turn_on
        self.speed_strong_slowdown = speed["strong_slowdown"]
        self.speed_limit_acceleration = speed["limit_acceleration"]
        self.catchup_min_distance_m = speed["catchup_min_distance_m"]
        self.seen_occlusion = torch.zeros(self.rows, dtype=torch.bool, device=device)
        if config.get("wave2", {}).get("arm") == "brake":
            self.brake_tail = ppo_wave2.empty_tail(self.rows, device)
        self.applied = "applied_ratio" in config or "exploration" in config
        if self.applied:
            self.applied_previous = torch.zeros(self.rows, 2, device=device)

    def checkpoint(self):
        saved = super().checkpoint()
        saved["world_version"] = WORLD_VERSION
        if self.applied:
            saved["applied_previous"] = self.applied_previous.detach().cpu().clone()
        if hasattr(self, "brake_tail"):
            saved["brake_tail"] = self.brake_tail.detach().cpu().clone()
            ppo_wave2.verify_tail(saved, self.rows, True)
        verify_worlds(saved)
        return saved

    def restore(self, saved):
        verify_worlds(saved)
        if self.applied:
            from .ppo_likelihood import verify_applied_boundary

            verify_applied_boundary(saved, self.rows)
            self.applied_previous = saved["applied_previous"].to(self.device).clone()
        brake = hasattr(self, "brake_tail")
        ppo_wave2.verify_tail(saved, self.rows, brake)
        if brake:
            self.brake_tail = saved["brake_tail"].to(self.device).clone()
        super().restore(saved)
