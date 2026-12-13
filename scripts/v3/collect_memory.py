"""Gather training-only sequences on a mixture of exploring teacher and learner paths.

The recording policy has no interface for truth. A separate training driver may
override the action with a noisy demonstration. Held-out episodes use the V2
runner instead, without this driver. Only the first trajectory per row is used.
"""

import json
import math
import time
from pathlib import Path

import torch
import yaml
from flytrack_v2.model import load_policy
from flytrack_v2.world.wind import WindConfig
from flytrack_v3.diagnostics import DiagnosticWorld, kinematics
from flytrack_v3.memory import MemoryActor
from flytrack_v3.train import reject_r1, save_state, sha256

from scripts.v2.evaluate_v2 import scenario_configs

ROOT = Path(__file__).resolve().parents[2]


def make_world(contract, protocol, parent, world, motion, names, device):
    if world not in protocol["worlds"] or not set(names) <= set(protocol["scenarios"]):
        raise ValueError("unsupported collection environment")
    return DiagnosticWorld(
        contract,
        num_envs=len(names),
        scenarios=names,
        options=dict(
            episode_seconds=protocol["episode_seconds"],
            target_motion=motion,
            plume_model="puff",
            domain_randomization=False,
        ),
        scenario_configs=scenario_configs(protocol["noise_scale"], parent),
        device=device,
        reward="track_v2",
        occlusion_view="hide_target",
        wind=WindConfig(speed_m_s=parent["tuning"]["wind_speed_m_s"]) if world == "wind" else None,
    )


def explore_command(distance, bearing, outward, params, noise):
    """Draw trajectories at different stand-offs and headings. This is not a label."""
    gap = params[:, 0]
    turn = (1.6 * bearing + noise[:, 1] * params[:, 1]).clamp(-1.5, 1.5)
    speed = (outward + 0.58 * (distance - gap) + noise[:, 0] * 0.08).clamp(0, 0.5)
    return torch.stack((speed * bearing.cos().clamp_min(0), turn), dim=1)


@torch.no_grad()
def gather(
    artifact, out, world, offset, counts, *, head=None, device="cuda", demo=0.75, expected=None
):
    reject_r1()
    start = time.monotonic()
    torch.set_num_threads(1)
    cfg = ROOT / "configs/v3/evaluation_protocol.yaml"
    protocol = yaml.safe_load(cfg.read_text())
    if expected is not None and (sha256(cfg) != expected or protocol["status"] != "frozen"):
        raise ValueError("formal training needs a frozen protocol")
    v2 = ROOT / protocol["parent"]
    if sha256(v2) != protocol["parent_sha256"]:
        raise ValueError("parent protocol mismatch")
    parent = yaml.safe_load(v2.read_text())
    ranges = protocol["episode_seeds"]
    policy = load_policy(artifact, device=device).eval()
    seed = policy.config.init_seed
    if seed not in protocol["train_seeds"] or len(counts) != len(protocol["scenarios"]):
        raise ValueError("invalid seed or scenario grid")
    if (
        min(counts) < 0
        or offset < 0
        or offset + sum(counts) > ranges["stride"]
        or not 0 <= demo <= 1
    ):
        raise ValueError("invalid rollout size or demonstration proportion")
    names = [name for name, n in zip(protocol["scenarios"], counts, strict=True) for _ in range(n)]
    n = len(names)
    if not n:
        raise ValueError("no collection episodes")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    backbone = sha256(Path(artifact) / "SHA256SUMS")
    base = ranges["explore"] + ranges["stride"] * seed + offset
    rng = torch.Generator(device=device).manual_seed(base)
    if head is not None:
        from flytrack_v3.learn import load_memory

        readout = load_memory(head, backbone).to(device)
    else:
        readout = None
    actor = MemoryActor(policy, readout)
    sim = make_world(policy.contract, protocol, parent, world, protocol["motions"], names, device)
    obs = sim.reset(None, torch.arange(base, base + n, device=device))
    motion = sim._state["wander"].clone()
    actor.reset(n, torch.device(device))
    truth = sim.privileged()
    live = torch.ones(n, dtype=torch.bool, device=device)
    reset = None
    params = torch.rand(n, 3, device=device, generator=rng)
    teacher = params[:, 2:3] < demo
    params[:, 0] = 0.48 + 0.94 * params[:, 0].square()
    params[:, 1] = 0.04 + 0.52 * params[:, 1]
    rho = math.exp(-0.05 / 0.8)
    noise = torch.zeros(n, 2, device=device)
    history = []
    steps = round(protocol["episode_seconds"] / protocol["dt_s"])
    for index in range(steps):
        action = actor.act(obs, reset)
        d, b, closing, outward = kinematics(truth)
        noise = noise * rho + math.sqrt(1 - rho * rho) * torch.randn(
            n, 2, device=device, generator=rng
        )
        behavior = torch.where(teacher, explore_command(d, b, outward, params, noise), action)
        result = sim.step(behavior)
        history.append(
            (
                actor.features,
                live,
                torch.stack((d, b, closing, outward), dim=1),
                behavior,
                result.info["contact_code"],
                result.info["tracked"],
            )
        )
        reset = result.terminated | result.truncated
        truth, obs = result.final_privileged, result.obs
        live = live & ~reset
        if (index + 1) % 300 == 0:
            print(world, offset, index + 1, round(time.monotonic() - start, 2), flush=True)
    if live.any():
        raise ValueError("incomplete exploration")
    trace = {}
    for key, series in zip(
        ("x", "live", "truth", "applied_request", "contact", "tracked"),
        zip(*history, strict=True),
        strict=True,
    ):
        trace[key] = torch.stack(series, dim=1).cpu()
    for x in trace.values():
        if not x.isfinite().all():
            raise ValueError("nonfinite trajectory")
        x[~trace["live"]] = 0
    meta = dict(
        split="explore",
        protocol=sha256(cfg),
        backbone=backbone,
        seed=seed,
        variant=policy.variant,
        world=world,
        base=base,
        counts=list(counts),
        demo=demo,
        device=device,
        torch=str(torch.__version__),
        actor_source=sha256(ROOT / "python/flytrack_v3/memory.py"),
        collector=sha256(__file__),
        readout=sha256(Path(head) / "head.pt") if head is not None else None,
    )
    samples = int(trace["live"].sum())
    wall = time.monotonic() - start
    payload = dict(meta=meta, names=names, wander=motion.cpu(), teacher=teacher.cpu(), trace=trace)
    digest = save_state(folder / "sequences.pt", payload)
    report = dict(
        meta=meta,
        sha256=digest,
        samples=samples,
        seconds=wall,
        rate=samples / wall,
        seconds_with_write=time.monotonic() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
    )
    (folder / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "COLLECTED",
        folder.name,
        samples,
        round(wall, 2),
        round(samples / wall, 2),
        digest,
        flush=True,
    )
    return report
