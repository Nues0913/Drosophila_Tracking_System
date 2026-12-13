"""Closed-loop factorial diagnostic. No new actor can be saved or deployed here.

Swap the three core vectors and the pre-specified Eq. 10 coefficient independently.
Each arm runs its own intact receptor and neural state from the first step.
"""

import argparse
import time
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.eval.runner import json_line, run_episodes, to_records
from flytrack_v3.circuit import (
    SPEED,
    CircuitActor,
    changes,
    check_anatomy,
    fingerprint,
    frozen_fingerprint,
    load_circuit,
)
from flytrack_v3.deterministic import MatchedInference
from flytrack_v3.diagnostics import Recorder
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings, simulation, summary

CAPACITY = "a631fb495e27bc2ac6bce34c18eab58c581293dd14f872e4fda283cf0275c957"
ARMS = ("parent", "coefficient", "core", "both")


def coefficient(path, circuit, card):
    if file_sha256(path) != CAPACITY:
        raise ValueError("require the registered training-only fit")
    info = read(path)
    source = info["reports"]["ppo1-48"]
    p = circuit.policy
    if (
        info["parent"] != circuit.parent_digest
        or info["seed"] != p.config.init_seed
        or info["frozen"] != frozen_fingerprint(p)
        or info["protocol"] != file_sha256(DEV)
        or info["split"] != "collect"
        or info["readout_names"] != list(SPEED)
        or source["dynamics"] != card["dynamics"]
    ):
        raise ValueError("capacity estimate does not apply to this circuit")
    fit = source["fits"]
    weight = p.readout.speed_weight
    if not torch.equal(weight, weight.new_tensor(fit["original"]["coefficient"])):
        raise ValueError("starting coefficient mismatch")
    new = weight.new_tensor(fit["DNb05"]["coefficient"])
    if new.shape != (2,) or new[0] != weight[0] or not new.isfinite().all() or new[1] == weight[1]:
        raise ValueError("only the DNb05 coefficient can change")
    return new


def identity(policy):
    return dict(
        core=fingerprint(changes(policy)),
        frozen=frozen_fingerprint(policy),
        speed=policy.readout.speed_weight.tolist(),
        artifact=fingerprint(policy.state_dict()),
    )


class Parallel:
    """Only slice the batch. Arms share no observation, hidden state or command."""

    def __init__(self, actors):
        self.actors = tuple(actors)

    def reset(self, batch, device):
        self.size, rem = divmod(batch, len(self.actors))
        if rem or not self.size:
            raise ValueError("incomplete arms")
        for actor in self.actors:
            actor.reset(self.size, device)

    def act(self, obs, reset_mask):
        actions = []
        for i, actor in enumerate(self.actors):
            section = slice(i * self.size, (i + 1) * self.size)
            local = {k: v[section] for k, v in obs.items()}
            mask = None if reset_mask is None else reset_mask[section]
            actions.append(actor.act(local, mask))
        self.features = torch.cat([a.features for a in self.actors])
        return torch.cat(actions)


def check_pairing(values, arms, live=None):
    if not values.isfinite().all() or len(values) % arms or not len(values):
        raise ValueError("invalid paired history")
    x = values.reshape(arms, -1, *values.shape[1:])
    diff = (x.double() - x[:1].double()).abs()
    if live is not None:
        if live.shape != values.shape[:-1] or live.dtype != torch.bool:
            raise ValueError("bad episode mask")
        mask = live.reshape(arms, -1, *live.shape[1:])
        diff = diff[mask & mask[:1]]
    maximum = float(diff.max())
    if maximum > 1e-9:
        raise ValueError("different initial conditions or external trajectories")
    return maximum


def target_audit(trace, count, dt):
    """A collision can end one arm several physics substeps before its peers."""
    live = trace["live"]
    time_s = trace["time"].double()
    poses = trace["target"]
    if (
        time_s.shape != live.shape
        or poses.shape[:-1] != live.shape
        or len(live) % count
        or not time_s.isfinite().all()
        or not poses.isfinite().all()
    ):
        raise ValueError("invalid target trajectory")
    end = dt * torch.arange(1, live.shape[1] + 1, dtype=torch.float64)
    early = live & (time_s < end - 1e-9)
    if (early & ~(trace["collision"] & trace["end"])).any() or (
        live & ((time_s > end + 1e-9) | (time_s <= end - dt))
    ).any():
        raise ValueError("misaligned clock or nonterminal short step")
    # Initial poses are checked at reset. Check every subsequent same-time
    # pair, including pairs still live after the reference arm has stopped.
    t = time_s.reshape(count, -1)
    mask = live.reshape(count, -1)
    xy = poses.reshape(count, -1, poses.shape[-1]).double()
    same, different, peak, other = 0, 0, 0.0, 0.0
    for i in range(count):
        for j in range(i):
            both = mask[i] & mask[j]
            simultaneous = (t[i] - t[j]).abs() <= 1e-9
            gap = (xy[i] - xy[j]).abs().amax(-1)
            matched = both & simultaneous
            stopped = both & ~simultaneous
            same += int(matched.sum())
            different += int(stopped.sum())
            if matched.any():
                peak = max(peak, float(gap[matched].max()))
            if stopped.any():
                other = max(other, float(gap[stopped].max()))
    if not same or peak > 1e-9:
        raise ValueError(f"external trajectories differ at equal times: {same}, {peak}")
    return dict(
        aligned_pairs=same,
        target_pose_error=peak,
        unequal_terminal_pairs=different,
        unequal_terminal_pose_gap=other,
        short_collision_steps=int(early.sum()),
    )


class PairedRecorder(Recorder):
    def reset(self, mask, seeds):
        obs = super().reset(mask, seeds)
        truth = self.privileged()
        self.start = {
            k: check_pairing(truth[k], len(self.actor.actors))
            for k in ("target_pose", "agent_pose")
        }
        self.observation = {k: check_pairing(x, len(self.actor.actors)) for k, x in obs.items()}
        return obs

    def step(self, action):
        result = super().step(action)
        self.trace[-1]["target"] = result.final_privileged["target_pose"].clone()
        return result


def compare(records, seeds, identities):
    n = len(seeds)
    if not n or len(identities) < 4 or len(records) != len(identities) * n:
        raise ValueError("missing episodes")
    effects = {}
    for i, name in enumerate(identities):
        part = records[i * n : (i + 1) * n]
        if [r["episode_seed"] for r in part] != seeds:
            raise ValueError("unpaired seeds")
        for r in part:
            r["arm"] = name
            r["artifact_sha256"] = identities[name]["artifact"]
            if r["success"] and (r["collision"] or r["steps"] != 1200):
                raise ValueError("invalid completed episode")
        result = summary(part)
        for scenario, row in result.items():
            subset = [r for r in part if r["scenario"] == scenario]
            row["mean_command_m_s"] = sum(r["command_m_s"] for r in subset) / len(subset)
        effects[name] = result
    return effects


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    n, seed, offset = 32, 1, 16000
    start = time.monotonic()
    if len(args.revision) != 40 or set(args.revision) - set("0123456789abcdef"):
        raise ValueError("expected the git revision")
    circuits = {k: load_circuit(args.models, REGISTRY, "VO2", seed, "cuda") for k in ARMS}
    base = circuits["parent"]
    initial = identity(base.policy)
    for c in circuits.values():
        if identity(c.policy) != initial:
            raise ValueError("different parent")
    saved = base.policy.readout.speed_weight.clone()
    source = restore_vectors(circuits["core"], args.vectors)
    restore_vectors(circuits["both"], args.vectors)
    replacement = coefficient(args.capacity, base, source)
    for k in ("coefficient", "both"):
        circuits[k].policy.readout.speed_weight[1].copy_(replacement[1])
    before = {}
    for k, c in circuits.items():
        check_anatomy(c.policy)
        before[k] = identity(c.policy)
    if (
        before["parent"]["core"] != before["coefficient"]["core"]
        or before["core"]["core"] != before["both"]["core"]
        or before["parent"]["frozen"] != before["core"]["frozen"]
        or before["coefficient"]["frozen"] != before["both"]["frozen"]
        or len({v["artifact"] for v in before.values()}) != len(ARMS)
    ):
        raise ValueError("factorial design is incomplete")

    def restore(c):
        c.policy.readout.speed_weight.copy_(saved)
        if frozen_fingerprint(c.policy) != initial["frozen"]:
            raise ValueError("failed coefficient restoration")

    return closed_loop(
        args,
        circuits,
        n,
        seed,
        offset,
        start,
        restore,
        source["vectors"],
        dict(capacity=CAPACITY, coefficient_restored=True),
    )


@torch.no_grad()
def closed_loop(args, circuits, n, seed, offset, start, restore, vectors, description):
    cfg, _ = settings()
    base = circuits["parent"]
    count = len(circuits)
    before = {name: identity(c.policy) for name, c in circuits.items()}
    initial = before["parent"]
    actors = [CircuitActor(c) for c in circuits.values()]
    rows = [
        dict(scenario=name, noise_scale=cfg["noise_scale"] if name == "noise" else None)
        for name in cfg["scenarios"]
        for _ in range(n)
    ]
    seeds = episode_numbers(cfg, "mechanism", seed, offset, n) * len(cfg["scenarios"])
    labels = [row["scenario"] for row in rows] * count
    sim = simulation(base.contract, args.world, args.motion, labels, base.policy.log_std.device)
    actor = Parallel(actors)
    recorder = PairedRecorder(sim, actor)
    args.out.mkdir(parents=True, exist_ok=False)
    with MatchedInference() as mode:
        result = run_episodes(recorder, actor, seeds * count, 1200, snapshot_step=0)
    if not mode.calls or check_pairing(torch.tensor(result.snapshot_xy), count):
        raise ValueError("unexpected start or reduction")
    for key, c in circuits.items():
        if identity(c.policy) != before[key]:
            raise ValueError("policy drift during intervention")
        restore(c)
    records = to_records(
        result,
        rows * count,
        run_id="mechanism",
        variant="VO2-intervention",
        train_seed=seed,
        world=args.world,
        motion=args.motion,
        artifact_sha256=initial["artifact"],
        commit=args.revision,
    )
    trace = recorder.finish(records)
    live = trace["live"]
    trajectory = target_audit(trace, count, base.contract.control_dt)
    for i, r in enumerate(records):
        r["command_m_s"] = float(trace["command"][i, live[i], 0].double().mean())
    effects = compare(records, seeds, before)
    path = args.out / "episodes.jsonl"
    path.write_text("".join(json_line(r) for r in records))
    meta = dict(
        world_version=WORLD_VERSION,
        split="mechanism",
        protocol=file_sha256(DEV),
        seed=seed,
        offset=offset,
        n=n,
        revision=args.revision,
        parent=base.parent_digest,
        vectors=vectors,
        intervention_only=True,
        arms=before,
        command_order=list(SPEED),
        world=args.world,
        motion=args.motion,
        start_error=recorder.start,
        observation_error=recorder.observation,
        **trajectory,
        **description,
        episodes=file_sha256(path),
        summation=type(mode).__name__,
        multiplications=mode.calls,
        seconds=time.monotonic() - start,
        effects=effects,
    )
    print("EXCHANGE", write_new(args.out / "manifest.json", meta), round(meta["seconds"], 1))
    for k, result in effects.items():
        print(k, {s: (x["success"], x["collision"]) for s, x in result.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "out", "vectors", "capacity"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--world", choices=settings()[0]["worlds"], required=True)
    parser.add_argument("--motion", choices=settings()[0]["motions"], required=True)
    parser.add_argument("--revision", required=True)
    run(parser.parse_args())
