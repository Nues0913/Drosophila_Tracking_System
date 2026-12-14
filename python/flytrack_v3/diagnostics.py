"""Read the terminal physics substep in float64, before the world auto-resets."""

from __future__ import annotations

import math

import torch
from flytrack_v2.world.v1compat import wrap

from flytrack_v3.world import V3World

CONTACTS = ("none", "target", "wall", "both")


def phase(when: float) -> str:
    if when < 8:
        return "before"
    return "during" if when < 38 else "after"


def contact_code(xy, target, lower, upper, agent_radius, target_radius):
    wall = ((xy < lower + agent_radius) | (xy > upper - agent_radius)).any(-1)
    touching = (xy - target).norm(dim=-1) <= agent_radius + target_radius
    return touching.int() + 2 * wall.int()


class DiagnosticWorld(V3World):
    def _info(self, tracked, collision, distance, bearing, occluded):
        info = super()._info(tracked, collision, distance, bearing, occluded)
        state = self._state
        info["contact_code"] = contact_code(
            state["pose"][:, :2],
            state["target"][:, :2],
            self._lo,
            self._hi,
            self.agent_radius,
            self.target_radius,
        )
        # _score tests the unrounded float64 distance. The public distance_m may
        # be float32 and can turn a just-outside sample into an exact 2.0.
        info["score_distance_m"] = distance.clone()
        info["substep_time"] = state["time"].clone()
        return info


def kinematics(truth):
    pose = truth["agent_pose"]
    delta = truth["target_pose"][:, :2] - pose[:, :2]
    distance = delta.norm(dim=1)
    bearing = wrap(torch.atan2(delta[:, 1], delta[:, 0]) - pose[:, 2])
    outward = (delta * truth["target_velocity"]).sum(1) / distance.clamp_min(1e-6)
    closing = truth["agent_velocity"][:, 0] * bearing.cos() - outward
    return distance, bearing, closing, outward


class Recorder:
    """Proxy passed to the original runner. Diagnostics never flow into the actor."""

    def __init__(self, world, actor):
        self.world, self.actor = world, actor
        self.device, self.num_envs = world.device, world.num_envs

    def reset(self, mask, seeds):
        self.trace = []
        self.truth = None
        self.obs = self.world.reset(mask, seeds)
        return self.obs

    def privileged(self):
        return self.world.privileged()

    def step(self, action):
        truth = self.truth if self.truth is not None else self.privileged()
        distance, bearing, closing, outward = kinematics(truth)
        result = self.world.step(action)
        info = result.info
        self.trace.append(
            {
                "x": self.actor.features,
                "d": distance,
                "bearing": bearing,
                "closing": closing,
                "outward": outward,
                "command": action,
                "applied": result.final_privileged["agent_velocity"],
                "valid": self.obs["valid"],
                "tracked": info["tracked"],
                "contact": info["contact_code"],
                "time": info["substep_time"],
                "collision": info["collision"],
                "end": result.terminated | result.truncated,
            }
        )
        # The runner only counts each row's first episode. Later episodes are masked below.
        self.truth, self.obs = result.final_privileged, result.obs
        return result

    def finish(self, records):
        data = {k: torch.stack([t[k] for t in self.trace], 1).cpu() for k in self.trace[0]}
        self.trace.clear()
        end = data["end"]
        if not end.any(1).all():
            raise ValueError("incomplete episode")
        lengths = end.long().argmax(1) + 1
        steps = torch.arange(1, end.shape[1] + 1)
        live = steps[None] <= lengths[:, None]
        if not torch.equal(data["contact"][live] > 0, data["collision"][live]):
            raise ValueError("unclassified or spurious first contact")
        for key, x in data.items():
            if not x.isfinite().all():
                raise ValueError(f"non-finite trace: {key}")
            x[~live] = 0
        data["live"] = live
        for i, row in enumerate(records):
            n = int(lengths[i])
            if n != row["steps"] or bool(data["contact"][i, n - 1]) != row["collision"]:
                raise ValueError("runner and first episode disagree")
            t = float(data["time"][i, n - 1])
            occluded = row["scenario"] == "occlusion"
            row["contact"] = CONTACTS[int(data["contact"][i, n - 1])]
            row["end_s"] = t
            row["contact_phase"] = (
                (phase(t) if occluded else "visible") if row["collision"] else None
            )
            row["fixed_window_tracking"] = (
                int(data["tracked"][i, 159:759].sum()) / 600 if occluded else None
            )
            row["survived_occlusion"] = t >= 38 if occluded else None
            if not math.isclose(
                float(data["tracked"][i].sum()) / n, row["tracking_fraction"], abs_tol=1e-6
            ):
                raise ValueError("tracking consistency error")
        return data
