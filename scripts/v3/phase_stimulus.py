"""Controlled open-loop laboratory stimuli. The actor sees only sensor arrays.

Rigidly move seeded V3 target paths to a common terminal geometry for the
approach/retreat pairs. These fixtures do not feed back actions or count as
closed-loop episodes. Preserve the world-specific plume and absent wind flag.
"""

import math

import numpy as np
import torch
from flytrack_v2.world.wind import antenna

from scripts.v3.circuit_world import simulation


def unit(angle):
    return torch.stack([angle.cos(), angle.sin()], -1)


def rotate(points, angle):
    x, y = points.unbind(-1)
    return x[..., None] * unit(angle) + y[..., None] * unit(angle + math.pi / 2)


def trajectory(sim):
    """Sample the actual seeded orbit or wander path at the 300 plume ticks."""
    s = sim._state
    t = s["time"]
    tick = sim.plume.integration_dt
    if abs(tick - 0.01) > 1e-9:
        raise ValueError("unexpected plume rate")
    poses = []
    offsets = torch.arange(1, 6, dtype=t.dtype, device=t.device)
    for i in range(60):
        sim._rebase_wander(s)
        times = ((5 * i + offsets) * tick)[None, :].expand(len(t), -1)
        sim._extend_wander(s, torch.ones_like(t, dtype=torch.bool), times[:, -1])
        pose, _ = sim._target_state(s, times)
        poses.append(pose)
        s["time"] = times[:, -1].clone()
    return torch.cat(poses, 1)


def retina(sim, poses, targets, hide):
    """Use the V3 retina; occlusion removes the target while preserving the walls."""
    s = sim._state
    r = sim.target_radius * s["visual_scale"][:, None].expand(-1, 2)
    if hide:
        r = torch.full_like(r, math.nan)
    return (
        sim.retina.render_target(
            poses[:, None].expand(-1, 2, -1).to(sim.dtype).contiguous(),
            s["wall_intensity"],
            targets[:, None].expand(-1, 2, -1).contiguous(),
            r.contiguous(),
            sim.target_height,
            s["target_intensity"],
        )
        .clamp(0.0, 1.0)
        .float()
    )


@torch.no_grad()
def fixture(contract, world, motion, seeds, device):
    n = len(seeds)
    sim = simulation(contract, world, motion, ["occlusion"] * (2 * n), device)
    obs = sim.reset(None, torch.tensor(seeds * 2, dtype=torch.long, device=device))
    s = sim._state
    path = trajectory(sim)
    if not torch.equal(path[:n], path[n:]):
        raise ValueError("unpaired exogenous paths")
    rng = np.array([np.random.default_rng(k).uniform(size=4) for k in seeds])
    draw = torch.as_tensor(rng, dtype=path.dtype, device=device).repeat(2, 1)
    heading = (draw[:, 0] * 2 - 1) * math.pi
    angle = (draw[:, 1] * 2 - 1) * math.radians(15)
    left = (18.0 + 18.0 * draw[:, 2]) * math.pi / 180.0
    center = path.new_tensor([sim.trajectory.center_x, sim.trajectory.center_y]).expand(2 * n, -1)
    final = center + 0.64 * unit(heading + angle)
    # Same observer, bearing, final distance and final target speed. Reverse radial motion.
    delta = path[:, :, :2] - path[:, -1:, :2]
    relative = rotate(delta, -path[:, -1:, 2])
    axis = (heading + angle).clone()
    axis[:n] += math.pi
    source = final[:, None] + rotate(relative, axis[:, None])
    stamps = torch.arange(1, 301, device=device, dtype=path.dtype) * 0.01 - 3.0
    own_speed = 0.12
    ego = center[:, None] + own_speed * stamps[None, :, None] * unit(heading)[:, None]
    gap = (source - ego).norm(dim=-1)
    closing = own_speed * angle.cos() - sim.trajectory.speed_m_s * torch.cos(axis - heading - angle)
    if (
        not torch.equal(source[:n, -1], source[n:, -1])
        or not torch.allclose(gap[:, -1], gap.new_full((2 * n,), 0.64))
        or not (closing[:n] > 0.03).all()
        or not (closing[n:] < -0.03).all()
        or gap.min() <= sim.agent_radius + sim.target_radius
    ):
        raise ValueError("invalid motion pairing")
    for x in (source, ego):
        if not ((x > sim._lo).all() and (x < sim._hi).all()):
            raise ValueError("outside fixture")
    on = torch.ones(2 * n, device=device, dtype=torch.bool)
    levels = []
    winds = []
    geometry = []
    vision = []
    # Record a single concentration per control step, using every 10 ms plume update.
    for t in range(300):
        sim._plume_tick(s, on, source[:, t])
        if t % 5 != 4:
            continue
        pose = torch.cat([ego[:, t], heading[:, None]], dim=1)
        concentration = sim._concentration(s, sim._odor_points(pose)).float()
        levels.append(concentration)
        measured = (
            antenna(s["wind"], heading, contract.antenna_angle_deg, contract.wind_reference_m_s)
            if world == "wind"
            else torch.zeros_like(concentration)
        )
        winds.append(measured.float())
        geometry.append(retina(sim, pose, source[:, t], True))
        # Last second of the same seeded path, presented on mirrored sides for B3/B4.
        if t >= 200:
            body = relative[:, t].clone()
            body[:, 0] += 0.80
            body[:, 1] = body[:, 1].abs()
            xy = rotate(body, left)
            xy[n:, 1] *= -1
            cue = center + rotate(xy, heading)
            vision.append(retina(sim, torch.cat((center, heading[:, None]), dim=1), cue, False))
    odor = torch.stack(levels)
    wind = torch.stack(winds)
    hidden = torch.stack(geometry)
    visible = torch.stack(vision)
    valid = obs["valid"]
    # Open loop uses noiseless 20 Hz sensor readouts at the control boundaries.
    if (
        not torch.equal(hidden[:, :n], hidden[:, n:])
        or not torch.equal(wind[:, :n], wind[:, n:])
        or not torch.all(valid[:, :3] == 1)
        or not torch.all(valid[:, 3] == int(world == "wind"))
        or any(not x.isfinite().all() for x in (odor, wind, visible, hidden, s["puff_xy"]))
    ):
        raise ValueError("invalid controlled sensor pair")
    magnitude = 0.15 + 0.45 * draw[:, 3].float()
    side = torch.stack([magnitude, magnitude * 0.1], 1)
    side[n:] = side[n:].flip(1)
    return dict(
        visible=visible,
        background=hidden[-1, :n],
        valid=valid[:n],
        contrast=side,
        wind=wind[-1, :n],
        geometry=hidden[:, :n],
        plume=odor,
        antennae=wind,
        closing=closing,
        gap=gap[:, 4::5],
        bearing=angle,
        heading=heading,
        ray=left,
        wind_speed=heading.new_tensor([sim.wind.speed_m_s if sim.wind else 0.0]),
    )
