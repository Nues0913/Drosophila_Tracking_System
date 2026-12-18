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
from flytrack_v2.train.data import pair_assignment, pair_transform
from flytrack_v2.world.teacher import OcclusionTeacher, PrivilegedTeacher
from flytrack_v3.chemistry import DETECT, WINDOW, present
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    changes,
    fingerprint,
    frozen_fingerprint,
    observations,
)
from flytrack_v3.control_modalities import mask_observations, restrictions, validate_mask
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.diagnostics import kinematics
from flytrack_v3.world import WORLD_VERSION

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
    disable_tf32()
    cfg, _ = settings()
    if (
        len(counts) != 4
        or min(counts) < 0
        or not 0 <= demo <= 1
        or chunk < 80
        or chunk % WINDOW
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
    teacher = OcclusionTeacher(PrivilegedTeacher(circuit.contract), walls=sim.walls, detect=DETECT)
    kinds, factors = (x.to(device) for x in pair_assignment([world], n))
    teacher_state = teacher.initial_state(n, device)
    motion = sim._state["wander"].clone()
    p = Path(out)
    p.mkdir(parents=True, exist_ok=False)
    rng = torch.Generator(device=device).manual_seed(seeds[0])
    # Change the assignment phase per round without changing its proportions.
    permutation = torch.randperm(n, device=device, generator=rng)
    kinds, factors = kinds[permutation], factors[permutation]
    policy.refresh_rest_state(full=True)
    sensory, voltage = circuit.initial_state(n, device)
    record = dict(
        code=[],
        kinematics=[],
        live=[],
        occluded=[],
        teacher=[],
        original=[],
        hits=[],
        raw_odor=[],
        odor_valid=[],
        case=[],
        case_pair=[],
        chemical=[],
        teacher_pair=[],
        demonstrated=[],
        kind=[],
    )
    starts = []
    live = torch.ones(n, dtype=torch.bool, device=device)
    for t in range(steps):
        if not t % chunk:
            starts.append(voltage)
        # This is the exact frozen sensor encoder and deployed central pathway.
        obs = mask_observations(obs, policy.variant)
        state_before = sensory
        code, sensory = policy.sense(observations(obs, circuit.contract), state_before)
        step = policy.forward_code(code, voltage)
        voltage = step.central_state
        action = step.dist.mode()
        truth = sim.privileged()
        d, b, closing, outward = kinematics(truth)
        past = teacher_state
        label, teacher_state = teacher.act(
            truth, obs, truth["agent_velocity"], teacher_state, limit_acceleration=False
        )
        shown = pair_transform(obs, kinds, factors, circuit.contract.antenna_angle_deg)
        hidden = truth["occluded"].bool()
        shown = {
            k: torch.where(hidden[:, None], shown[k], v) if k in {"wind", "odor"} else v
            for k, v in obs.items()
        }
        shown = mask_observations(shown, policy.variant)
        alt_label, _ = teacher.act(
            truth, shown, truth["agent_velocity"], past, limit_acceleration=False
        )
        # Replay the actual ORN adaptation under sustained intensity changes.
        # This branch shares the visual stream but never advances the acting state.
        if t % WINDOW == 0:
            alt_sensory = state_before
        altered, alt_sensory = policy.sense(shown, alt_sensory)
        record["raw_odor"].append(obs["odor"].clone())
        record["odor_valid"].append(obs["valid"][:, 2].clone())
        record["case"].append(teacher.cases(truth, obs))
        record["case_pair"].append(teacher.cases(truth, shown))
        record["kind"].append(kinds)
        record["chemical"].append(altered[:, policy.encoder.chemical_columns].clone())
        record["teacher_pair"].append(alt_label.float())
        demonstrate = torch.rand(n, device=device, generator=rng) < demo
        record["demonstrated"].append(demonstrate)
        behavior = torch.where(demonstrate[:, None], label, action)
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
    validate_mask(data, policy.variant)
    digest = save_state(p / "data.pt", data)
    meta = dict(
        world_version=WORLD_VERSION,
        frozen_version=FROZEN_VERSION,
        split="collect",
        variant=policy.variant,
        **restrictions(policy.variant),
        seed=seed,
        world=world,
        chunk=chunk,
        steps=steps,
        counts=list(counts),
        episodes=seeds,
        offset=offset,
        motion_wander=motion.cpu().tolist(),
        demo=demo,
        collection="observation-dagger-v1",
        detect=teacher.detect,
        pair_window=WINDOW,
        walls=list(sim.walls),
        teacher_actions=int(data["demonstrated"][valid].sum()),
        case_counts=torch.bincount(data["case"][valid].long(), minlength=4).tolist(),
        assignments=kinds.tolist(),
        factors=factors.tolist(),
        samples=int(valid.sum()),
        episode_lengths=valid.view(-1, n, chunk).sum((0, 2)).tolist(),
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


def validate_pairs(data, meta):
    mask = data["live"]
    case, other = data["case"], data["case_pair"]
    occluded = data["occluded"]
    found = present(data["raw_odor"], data["odor_valid"])
    if (
        case.dtype != torch.uint8
        or other.dtype != torch.uint8
        or case.shape != mask.shape
        or other.shape != mask.shape
        or data["chemical"].shape != (*mask.shape, 6)
        or data["teacher_pair"].shape != (*mask.shape, 2)
        or bool(((case > 3) | (other > 3)).any())
        or not torch.equal(case != 0, occluded)
        or not torch.equal(other != 0, occluded)
        or not torch.equal(case == 3, other == 3)
        or not torch.equal(case == 1, occluded & found & (case != 3))
        or torch.bincount(case[mask].long(), minlength=4).tolist() != meta["case_counts"]
    ):
        raise ValueError("mismatched teacher cases or raw receptor samples")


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
            m.get("world_version") != WORLD_VERSION
            or m.get("frozen_version") != FROZEN_VERSION
            or m.get("collection") != "observation-dagger-v1"
            or m.get("detect") != DETECT
            or m.get("pair_window") != WINDOW
            or m["split"] != "collect"
            or m["protocol"] != file_sha256(DEV)
            or m["parent"] != circuit.parent_digest
            or m["frozen"] != frozen
            or m["variant"] != policy.variant
            or m.get("modality_control") != restrictions(policy.variant).get("modality_control")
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
        validate_pairs(sample, m)
        validate_mask(sample, policy.variant)
        episode_live = live.view(-1, n, m["chunk"]).transpose(0, 1).reshape(n, -1)
        if episode_live.sum(1).tolist() != m.get("episode_lengths"):
            raise ValueError("first-episode lengths do not match the stored mask")
        if not episode_live[:, 0].all() or (episode_live[:, 1:] & ~episode_live[:, :-1]).any():
            raise ValueError("training sequence crosses an automatic reset")
        # Preserve the location of each chunk for deterministic state refresh.
        sample["block"] = torch.arange(len(live)) // n
        sample["row"] = torch.arange(len(live)) % n + sum(
            len(prev["episodes"]) for prev in manifests
        )
        sample["world"] = torch.full((len(live),), cfg["worlds"].index(m["world"]))
        parts.append({k: x[live[:, 0]] for k, x in sample.items()})
        manifests.append(m)
    if not parts:
        raise ValueError("no training inputs")
    batch = {k: torch.cat([x[k] for x in parts]).to(device) for k in parts[0]}
    return batch, manifests


def join_history(data, count):
    """Join consecutive recorded chunks from the same row, never a new episode.

    A row ending mid-window has zero padding after termination. Its remaining
    real observations retain their original mask and teacher assignment.
    """
    if count == 1:
        return data
    if count != 3:
        raise ValueError("unexpected history length")
    row, block = data["row"], data["block"]
    n, length = data["live"].shape
    if (
        not n
        or row.shape != (n,)
        or block.shape != (n,)
        or data["world"].shape != (n,)
        or row.dtype != torch.long
        or block.dtype != torch.long
        or data["live"].dtype != torch.bool
        or row.min() < 0
        or block.min() < 0
        or not data["live"][:, 0].all()
    ):
        raise ValueError("invalid history row")
    width = int(block.max()) + count
    ids = row * width + block
    if len(ids.unique()) != n:
        raise ValueError("duplicate history block")
    lookup = row.new_full(((int(row.max()) + 1) * width,), -1)
    lookup[ids] = torch.arange(n, device=row.device)
    prior = lookup[ids[block > 0] - 1]
    if (prior < 0).any() or not data["live"][prior, -1].all():
        raise ValueError("gap or restart in training history")
    if not torch.equal(data["world"][prior], data["world"][block > 0]):
        raise ValueError("joined history crosses worlds")
    first = (block % count == 0).nonzero().flatten()
    positions = lookup[ids[first, None] + torch.arange(count, device=row.device)]
    exists = positions >= 0
    if int(exists.sum()) != n:
        raise ValueError("lost history block")
    safe = positions.clamp_min(0)
    joined = dict(
        row=row[first],
        block=block[first] // count,
        world=data["world"][first],
        initial=data["initial"][first],
    )
    for k, v in data.items():
        if k in joined:
            continue
        if v.shape[:2] != (n, length):
            raise ValueError("unaligned training field")
        part = v[safe]
        part[~exists] = 0
        joined[k] = part.flatten(1, 2)
    live = joined["live"]
    if (live[:, 1:] & ~live[:, :-1]).any() or live.sum() != data["live"].sum():
        raise ValueError("padding changed the training horizon")
    return joined


def target(batch, gap=0.94, risk=1.0, teacher="radial"):
    """Supervisory signals only. All sensor inputs to the policy come from batch['code']."""
    if not (0.45 <= gap <= 1.5 and math.isfinite(risk) and 0 <= risk <= 10):
        raise ValueError("invalid teacher configuration")
    if teacher == "paper" and "case" in batch:
        # No geometric quantity may enter the observation loss or its weights.
        return batch["teacher"], batch["live"].float()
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
