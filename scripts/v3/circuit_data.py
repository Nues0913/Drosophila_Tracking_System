"""Training-only sensor sequences and privileged labels for a fixed, frozen encoder.

Save central voltages at the start of each chunk for truncated recurrent
backpropagation. No teaching signal, clock or auxiliary feature enters the actor.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.world.teacher import OcclusionTeacher, PrivilegedTeacher
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint, observations
from flytrack_v3.diagnostics import kinematics

from scripts.v3.circuit_io import read, save_state, write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings, simulation


def command(distance, bearing, outward, gap):
    """Privileged demonstration only. Anticipate radial motion and slow when misaligned."""
    aligned = bearing.cos().clamp_min(0)
    speed = (outward + 0.62 * (distance - gap)).clamp(0, 0.5) * aligned
    turn = (1.9 * bearing).clamp(-1.5, 1.5)
    return torch.stack((speed, turn), dim=1)


@torch.no_grad()
def collect(circuit, out, world, counts, offset, demo, chunk, revision, *, steps=1200):
    cfg, _ = settings()
    if (
        len(counts) != 4
        or min(counts) < 0
        or not 0 <= demo <= 1
        or chunk < 1
        or not 0 < steps <= 1200
        or steps % chunk
    ):
        raise ValueError("incomplete training sequences")
    torch.set_num_threads(1)
    started = time.monotonic()
    policy = circuit.policy
    device = policy.log_std.device
    n = sum(counts)
    seed = policy.config.init_seed
    seeds = episode_numbers(cfg, "collect", seed, offset, n)
    labels = [
        name for name, size in zip(cfg["scenarios"], counts, strict=True) for _ in range(size)
    ]
    sim = simulation(circuit.contract, world, cfg["motions"], labels, device)
    obs = sim.reset(None, torch.tensor(seeds, device=device))
    teacher = OcclusionTeacher(PrivilegedTeacher(circuit.contract))
    teacher_state = teacher.initial_state(n, device)
    motion = sim._state["wander"].clone()
    p = Path(out)
    p.mkdir(parents=True, exist_ok=False)
    rng = torch.Generator(device=device).manual_seed(seeds[0])
    sampled = torch.rand(n, 2, device=device, generator=rng)
    demonstrate = sampled[:, 0] < demo
    gap = 0.55 + sampled[:, 1] * 0.8
    policy.refresh_rest_state(full=True)
    sensory, voltage = circuit.initial_state(n, device)
    record = dict(code=[], kinematics=[], live=[], occluded=[], teacher=[], original=[], hits=[])
    starts = []
    live = torch.ones(n, dtype=torch.bool, device=device)
    for t in range(steps):
        if not t % chunk:
            starts.append(voltage)
        # This is the exact frozen sensor encoder and deployed central pathway.
        code, sensory = policy.sense(observations(obs, circuit.contract), sensory)
        step = policy.forward_code(code, voltage)
        voltage = step.central_state
        action = step.dist.mode()
        truth = sim.privileged()
        d, b, closing, outward = kinematics(truth)
        label, teacher_state = teacher.act(
            truth, obs, truth["agent_velocity"], teacher_state, limit_acceleration=False
        )
        demo_action = command(d, b, outward, gap)
        behavior = torch.where(demonstrate[:, None], demo_action, action)
        result = sim.step(behavior)
        record["code"].append(code)
        record["kinematics"].append(torch.stack((d, b, closing, outward), dim=1).float())
        record["live"].append(live)
        record["occluded"].append(truth["occluded"].bool())
        record["teacher"].append(label.float())
        record["original"].append(action)
        record["hits"].append(result.info["contact_code"].to(torch.uint8))
        obs = result.obs
        live = live & ~(result.terminated | result.truncated)
    if steps == 1200 and live.any():
        raise ValueError("an episode did not terminate")
    # Time-major flattened groups correspond to contiguous sequences, never to
    # concatenated episodes. Post-termination samples have exactly zero weight.
    data = {"initial": torch.cat(starts, dim=0).cpu()}
    for k, history in record.items():
        stacked = torch.stack(history)
        grouped = stacked.view(steps // chunk, chunk, n, *stacked.shape[2:])
        data[k] = grouped.transpose(1, 2).flatten(0, 1).contiguous().cpu()
    valid = data["live"]
    if not valid.any() or any(not x.isfinite().all() for x in data.values()):
        raise ValueError("invalid training trace")
    elapsed = time.monotonic() - started
    digest = save_state(p / "data.pt", data)
    meta = dict(
        split="collect",
        variant=policy.variant,
        seed=seed,
        world=world,
        chunk=chunk,
        steps=steps,
        counts=list(counts),
        episodes=seeds,
        offset=offset,
        motion_wander=motion.cpu().tolist(),
        demo=demo,
        demonstrated=demonstrate.cpu().tolist(),
        demo_gap=gap.cpu().tolist(),
        samples=int(valid.sum()),
        contact=int((data["hits"][valid] > 0).sum()),
        occluded=int(data["occluded"][valid].sum()),
        seconds=elapsed,
        sha256=digest,
        revision=revision,
        protocol=file_sha256(DEV),
        parent=circuit.parent_digest,
        source=fingerprint(changes(policy)),
        frozen=frozen_fingerprint(policy),
        device=str(device),
        torch=str(torch.__version__),
    )
    write_new(p / "manifest.json", meta)
    print(
        "COLLECTED", world, meta["samples"], meta["contact"], round(elapsed, 2), digest, flush=True
    )
    return meta


def training_set(circuit, folders, device):
    cfg, _ = settings()
    policy = circuit.policy
    seen, parts, manifests = set(), [], []
    frozen = frozen_fingerprint(policy)
    for folder in folders:
        p = Path(folder)
        m = read(p / "manifest.json")
        n = sum(m["counts"])
        seeds = episode_numbers(cfg, "collect", policy.config.init_seed, m["offset"], n)
        keys = {(m["world"], s) for s in seeds}
        if (
            m["split"] != "collect"
            or m["protocol"] != file_sha256(DEV)
            or m["parent"] != circuit.parent_digest
            or m["frozen"] != frozen
            or m["variant"] != policy.variant
            or m["seed"] != policy.config.init_seed
            or m["world"] not in cfg["worlds"]
            or seen & keys
            or seeds != m["episodes"]
            or (manifests and manifests[0]["chunk"] != m["chunk"])
            or file_sha256(p / "data.pt") != m["sha256"]
        ):
            raise ValueError("unverified or repeated training input")
        seen.update(keys)
        sample = torch.load(p / "data.pt", map_location="cpu", weights_only=True)
        shape = (n * m["steps"] // m["chunk"], m["chunk"])
        live = sample["live"]
        if (
            live.shape != shape
            or live.dtype != torch.bool
            or sample["initial"].shape != (shape[0], policy.graph.n_nodes)
            or sample["code"].shape != (*shape, policy.encoder.layout.code_size)
            or sample["kinematics"].shape != (*shape, 4)
            or sample["teacher"].shape != (*shape, 2)
            or sample["original"].shape != (*shape, 2)
            or sample["occluded"].shape != shape
            or int(live.sum()) != m["samples"]
            or any(not x.isfinite().all() for x in sample.values())
        ):
            raise ValueError("invalid training tensor")
        episode_live = live.view(-1, n, m["chunk"]).transpose(0, 1).reshape(n, -1)
        if not episode_live[:, 0].all() or (episode_live[:, 1:] & ~episode_live[:, :-1]).any():
            raise ValueError("training sequence crosses an automatic reset")
        parts.append({k: x[live[:, 0]] for k, x in sample.items()})
        manifests.append(m)
    if not parts:
        raise ValueError("no training inputs")
    batch = {k: torch.cat([x[k] for x in parts]).to(device) for k in parts[0]}
    return batch, manifests


def target(batch, gap=0.94, risk=1.0, teacher="radial"):
    """Supervisory signals only. All sensor inputs to the policy come from batch['code']."""
    if not (0.45 <= gap <= 1.5 and math.isfinite(risk) and 0 <= risk <= 10):
        raise ValueError("invalid teacher configuration")
    d, b, closing, outward = batch["kinematics"].unbind(dim=2)
    if teacher == "pace":
        # Training-only teacher. For aligned approaches, match the target's
        # radial speed with a bounded gap correction. Keep the observed
        # action for every turn and for every speed outside occlusion.
        near = d - 0.5 * closing.clamp_min(0) < 0.8
        command_v = (outward + 0.18 * (d - gap)).clamp(0.08, 0.32)
        command_v = torch.where(b.cos() >= 0.5, command_v, 0.18)
        hidden = batch["occluded"]
        y = batch["original"].clone()
        y[..., 0] = torch.where(hidden, command_v, y[..., 0])
        return y, (1.0 + risk * (near & hidden)) * batch["live"]
    if teacher == "radial":
        y = command(d.flatten(), b.flatten(), outward.flatten(), gap).view(*d.shape, 2)
    elif teacher == "paper":
        y = batch["teacher"]
    else:
        raise ValueError("unknown label rule")
    danger = (d - 0.5 * closing.clamp_min(0) < 0.80).float()
    weights = 1.0 + risk * danger + 0.5 * batch["occluded"].float()
    return y, weights * batch["live"]
