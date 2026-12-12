"""Bounded evaluation batches. Labels stay in this runner, outside each policy.

Primary and paired counterfactual rows share a world batch. The world receives
the original scenario configuration, with separately scaled noise on sensitivity
rows only. Every episode receives its explicit, identical paired environment seed.
"""

import torch
from flytrack_v2.eval.runner import rotate_wind, swap_odor


def blocks(protocol, variant, world, *, parent_only=False, secondary=True):
    """(analysis,scenario,noise scale) blocks in deterministic row order."""
    scale = protocol["noise_scale"]
    normal = ("main", "normal", None)
    if parent_only or variant == "VO-late":
        return [normal]
    groups = [("main", name, scale if name == "noise" else None) for name in protocol["scenarios"]]
    if variant in protocol["variants"] and secondary:
        groups.extend(("sensitivity", "noise", s) for s in protocol["sensitivity"])
        if variant == "VO3":
            groups.append(("speed_clamp", "normal", None))
        if variant in ("VO3", "GRU3") and world == "wind":
            groups.extend((kind, "occlusion", None) for kind in ("odor_swap", "wind_rotate"))
    return groups


def set_noise(sim, groups, count, parent):
    """Same calculation as V2 scenario_configs(), before any step or graph capture."""
    base = parent["scenarios"]["noise"]["base_at_scale_1"]
    if sim.num_envs != len(groups) * count or set(base) != set(sim.noise):
        raise ValueError("wrong batch or noise contract")
    for key, values in sim.noise.items():
        for index, (run, name, scale) in enumerate(groups):
            part = values[index * count : (index + 1) * count]
            expected = scale * base[key] if name == "noise" else 0.0
            if run == "sensitivity":
                part.fill_(expected)
            if not torch.equal(part, torch.full_like(part, expected)):
                raise ValueError("incorrect noise scale")


class Experiments:
    """Apply only registered counterfactuals. No teacher or observation of simulator state."""

    def __init__(self, actor, groups, count, protocol, contract):
        self.actor = actor
        self.ranges = {
            k: slice(i * count, (i + 1) * count)
            for i, (k, _, _) in enumerate(groups)
            if k in ("speed_clamp", "odor_swap", "wind_rotate")
        }
        self.count = count * len(groups)
        self.start, self.end = [round(s / protocol["dt_s"]) for s in protocol["occlusion_s"]]
        self.speed = protocol["gates"]["A3"]["clamp_m_s"]
        self.rotate = rotate_wind(
            protocol["gates"]["E1"]["wind_rotation_deg"], contract.antenna_angle_deg
        )

    def reset(self, batch, device):
        if batch != self.count:
            raise ValueError("wrong evaluation batch size")
        self.step = 0
        self.features = torch.empty((batch, 0), device=device)
        self.actor.reset(batch, device)

    def act(self, obs, reset_mask):
        # Only each row's first episode contributes to run_episodes. Window indices
        # are relative to that common reset. Later auto-reset episodes are discarded.
        shown = obs
        if self.start <= self.step < self.end:
            for kind, sensor, transform in (
                ("odor_swap", "odor", swap_odor),
                ("wind_rotate", "wind", self.rotate),
            ):
                part = self.ranges.get(kind)
                if part is not None:
                    modified = obs[sensor].clone()
                    modified[part] = transform({sensor: obs[sensor][part]})[sensor]
                    shown = {**shown, sensor: modified}
        action = self.actor.act(shown, reset_mask)
        if (part := self.ranges.get("speed_clamp")) is not None:
            action = action.clone()
            action[part, 0] = self.speed
        self.step += 1
        return action
