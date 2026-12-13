"""Paired closed-loop interventions with a common intact pre-intervention history.

Development only. No operator from this file is available to the deployment actor.
The control window uses the original protocol clock (steps 160 through 759).
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.eval.runner import json_line, rotate_wind, run_episodes, swap_odor, to_records
from flytrack_v2.interfaces import reset_rows
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint, load_circuit, observations
from flytrack_v3.deterministic import MatchedInference
from flytrack_v3.diagnostics import Recorder
from flytrack_v3.lesions import BALANCE_TOLERANCE, Perturbation, digest
from flytrack_v3.narrow import NarrowInference
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_probe import cases
from scripts.v3.circuit_world import DEV, episode_numbers, settings, simulation, summary

ONSET, RELEASE = 160, 760
PAIR = ("intact", "sham")
MEMORY = ("reset_core", "reset_frontend", "reset_orn", "reset_sensory", "reset_all")
SENSOR = ("swap_odor", "rotate_wind")


def groups(p, cfg, selected):
    if set(selected) & set(PAIR) or not selected or len(set(selected)) != len(selected):
        raise ValueError("use distinct interventions in addition to intact and sham")
    anatomy = dict(cases(p, cfg["interventions"], selected))
    out = {}
    for key in (*PAIR, *selected):
        if key in anatomy:
            params = anatomy[key]
            if "unavailable" in params:
                raise ValueError(f"unavailable control {key}: {params['unavailable']}")
            out[key] = Perturbation.create(p, **params)
        elif key in PAIR + MEMORY + SENSOR:
            out[key] = Perturbation.create(p) if key == "sham" else None
        else:
            raise ValueError("unregistered intervention " + key)
    return out


def replicate(sensory, voltage, count):
    return (
        sensory._replace(
            frontend=sensory.frontend.repeat(1, count),
            odor_K=sensory.odor_K.repeat(count, 1, 1),
        ),
        voltage.repeat(count, 1),
    )


def reset_parts(sensory, voltage, initial, keys, n):
    """One pulse just before sensing. The reset reference is the actor's original rest."""
    s0, v0 = initial
    for i, key in enumerate(keys):
        row = slice(i * n, (i + 1) * n)
        if key in ("reset_core", "reset_all"):
            voltage[row] = v0
        if key in ("reset_orn", "reset_sensory", "reset_all"):
            sensory.odor_K[row] = s0.odor_K
        if key in ("reset_frontend", "reset_sensory", "reset_all"):
            sensory.frontend[:, 2 * row.start : 2 * row.stop] = s0.frontend


def identical_inputs(x, live, n):
    """Post-contact rows can auto-reset. Compare all live copies to the intact observation."""
    blocks = x.reshape(-1, n, *x.shape[1:])
    eq = (blocks == blocks[:1]) | (blocks.isnan() & blocks[:1].isnan())
    return (eq.reshape(-1, n, eq.numel() // len(x)).all(dim=-1) | ~live).all()


class Experiment:
    """A lab fixture for simultaneous, independently simulated copies of one circuit."""

    def __init__(self, circuit, arms, n):
        self.circuit, self.arms, self.n = circuit, arms, n
        self.count = len(arms)
        self.turn_wind = rotate_wind(90.0, circuit.contract.antenna_angle_deg)

    def reset(self, batch, device):
        if batch != self.count * self.n:
            raise ValueError("wrong block size")
        self.tick = 0
        self.live = torch.ones(self.n, dtype=torch.bool, device=device)
        self.same = torch.ones((), dtype=torch.bool, device=device)
        self.circuit.policy.refresh_rest_state(full=True)
        self.ref = self.circuit.initial_state(self.n, device)
        self.state = self.circuit.initial_state(self.n, device)

    def common(self, obs, mask):
        # All rows of a pair have the same world history. Evaluate that one
        # intact neural trajectory and fork all internal states at the onset.
        if mask is not None:
            self.same &= identical_inputs(mask, self.live, self.n)
            self.live &= ~mask[: self.n]
        for x in obs.values():
            self.same &= identical_inputs(x, self.live, self.n)
        baseline = {k: x[: self.n] for k, x in obs.items()}
        action, self.state, dn = self.circuit(
            baseline, self.state, None if mask is None else mask[: self.n]
        )
        self.features = dn.repeat(self.count, 1)
        return action.repeat(self.count, 1)

    def alter(self, obs):
        out = dict(obs)
        for i, k in enumerate(self.arms):
            if k not in SENSOR:
                continue
            row = slice(i * self.n, (i + 1) * self.n)
            field, op = ("odor", swap_odor) if k == "swap_odor" else ("wind", self.turn_wind)
            out[field] = obs[field].clone()
            out[field][row] = op({field: obs[field][row]})[field]
        return out

    @torch.no_grad()
    def act(self, obs, reset_mask):
        t = self.tick
        self.tick += 1
        if t < ONSET:
            return self.common(obs, reset_mask)
        p = self.circuit.policy
        obs = observations(obs, self.circuit.contract)
        if t == ONSET:
            self.same &= identical_inputs(reset_mask, self.live, self.n)
            self.live &= ~reset_mask[: self.n]
            for x in obs.values():
                self.same &= identical_inputs(x, self.live, self.n)
            if not bool(self.same):
                raise ValueError("counterfactual prefixes did not match")
            self.state = replicate(*self.state, self.count)
            reset_parts(*self.state, self.ref, self.arms, self.n)
        if t >= RELEASE:
            command, self.state, self.features = self.circuit(obs, self.state, reset_mask)
            return command
        sensory, voltage = self.state
        if reset_mask is not None:
            sensory = p.reset_sensory_state(sensory, reset_mask)
            initial = p.initial_central_state(len(voltage), voltage.device)
            voltage = reset_rows(voltage, initial, reset_mask)
        codes, sensory = p.sense(self.alter(obs), sensory)
        blocks = []
        for code, v, op in zip(
            codes.split(self.n), voltage.split(self.n), self.arms.values(), strict=True
        ):
            if op is None:
                step = p.forward_code(code, v)
                blocks.append((step.dist.mode(), step.central_state, step.aux["dn_rates"]))
            else:
                blocks.append(op.advance(p, code, v))
        command, voltage, self.features = (torch.cat(seq) for seq in zip(*blocks, strict=True))
        self.state = sensory, voltage
        return command


def evaluate_pairs(records, data, xy, keys, episodes):
    """Check case pairing, sham equality and the pre-treatment 1 cm bound."""
    n = len(episodes)
    if [r["episode_seed"] for r in records] != episodes * len(keys):
        raise ValueError("incorrect episode pairing")
    if list(keys)[:2] != list(PAIR) or xy is None:
        raise ValueError("missing controls or snapshot")
    positions = torch.as_tensor(xy, dtype=torch.float64).reshape(len(keys), n, 2)
    if not positions.isfinite().all():
        raise ValueError("non-finite onset position")
    live = data["live"][:, ONSET].view(len(keys), n)
    if not torch.equal(live, live[0].expand_as(live)) or not live[0].any():
        raise ValueError("pre-window survival differs or is zero")
    delta = (positions - positions[:1]).norm(dim=-1)
    maximum = float(delta[live].max())
    if maximum > 0.01:
        raise ValueError("onset mismatch exceeds one cm")
    for name in ("command", "x", "live", "tracked", "contact"):
        x = data[name]
        if not torch.equal(x[:n], x[n : 2 * n]):
            raise ValueError(f"sham failed for {name}")
        blocks = x[:, :ONSET].reshape(len(keys), n, ONSET, *x.shape[2:])
        if not torch.equal(blocks, blocks[:1].expand_as(blocks)):
            raise ValueError(f"pre-window mismatch for {name}")
    if records[:n] != records[n : 2 * n]:
        raise ValueError("sham changed the episode record")
    effects = {}
    for i, arm in enumerate(keys):
        rows = slice(i * n, (i + 1) * n)
        action = (data["command"][rows, ONSET] - data["command"][:n, ONSET]).abs()
        dn = (data["x"][rows, ONSET] - data["x"][:n, ONSET]).abs()
        for j, record in enumerate(records[rows]):
            # Success before first contact only. Fill the remainder with zero
            # even when a visible episode ends before the intervention.
            idx = i * n + j
            hits = data["tracked"][idx, ONSET:RELEASE].flatten().bool()
            alive = data["live"][idx, ONSET:RELEASE]
            if hits.shape != alive.shape:
                raise ValueError("one tracking bit per action is required")
            record.update(
                intervention=arm,
                intervention_tracked=int((hits & alive).sum()),
                intervention_fraction=int((hits & alive).sum()) / (RELEASE - ONSET),
                live_at_onset=bool(live[i, j]),
                onset_separation_m=float(delta[i, j]) if live[i, j] else None,
                onset_dn_l1=float(dn[j].sum()) if live[i, j] else None,
            )
        effects[arm] = dict(
            summary=summary(records[rows]),
            intervention_fraction=sum(r["intervention_fraction"] for r in records[rows]) / n,
            dn_onset_mean_absolute=float(dn[live[i]].mean()),
            command_onset_mean_absolute=action[live[i]].mean(0).tolist(),
            paired_gain=sum(
                r["success"] and not b["success"]
                for r, b in zip(records[rows], records[:n], strict=True)
            ),
            paired_loss=sum(
                b["success"] and not r["success"]
                for r, b in zip(records[rows], records[:n], strict=True)
            ),
        )
    return dict(
        onset_max_distance_m=maximum,
        pre_window_identical=True,
        sham_identical=True,
        exposed_per_group=int(live[0].sum()),
        effects=effects,
    )


@torch.no_grad()
def run(args):
    cfg, _ = settings()
    n = args.episodes
    if len(args.revision) != 40 or set(args.revision) - set("0123456789abcdef"):
        raise ValueError("unknown experiment revision")
    if args.device == "cuda" and args.narrow:
        raise ValueError("CPU only kernel")
    if args.world != "wind" and "rotate_wind" in args.arms:
        raise ValueError("cannot rotate an absent channel")
    torch.set_num_threads(1)
    episodes = episode_numbers(cfg, "mechanism", args.seed, args.offset, n)
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    mode = (
        MatchedInference()
        if args.device == "cuda"
        else NarrowInference(args.narrow)
        if args.narrow
        else nullcontext()
    )
    with mode:
        c = load_circuit(args.models, REGISTRY, "VO2", args.seed, args.device)
        p = c.policy
        if args.vectors:
            restore_vectors(c, args.vectors)
        before = fingerprint(changes(p)), frozen_fingerprint(p)
        arms = groups(p, cfg, args.arms)
        actor = Experiment(c, arms, n)
        names = [args.scenario] * (n * len(arms))
        sim = simulation(c.contract, args.world, args.motion, names, p.log_std.device)
        recorder = Recorder(sim, actor)
        result = run_episodes(recorder, actor, episodes * len(arms), 1200, snapshot_step=ONSET)
        if (fingerprint(changes(p)), frozen_fingerprint(p)) != before:
            raise ValueError("intervention modified the policy")
    rows = to_records(
        result,
        [{"scenario": name} for name in names],
        run_id="mechanism",
        variant="VO2" if before[0] == c.initial_dynamics else "VO3",
        train_seed=args.seed,
        world=args.world,
        motion=args.motion,
        artifact_sha256=before[0],
        commit=args.revision,
    )
    data = recorder.finish(rows)
    check = evaluate_pairs(rows, data, result.snapshot_xy, arms, episodes)
    path = args.out / "episodes.jsonl"
    path.write_text("".join(json_line(r) for r in rows))
    descriptions = {k: op.description if op else dict(kind=k) for k, op in arms.items()}
    for key, op in arms.items():
        if descriptions[key]["kind"] != "rewire":
            continue
        # Recover the original slot order from the CSR actually used.
        src = op.layout.columns.cpu().numpy()[np.argsort(op.layout.order)]
        if digest(src) != descriptions[key]["source_sha256"]:
            raise ValueError("rewired sources differ from the executed CSR")
        path_src = args.out / f"sources-{descriptions[key]['seed']}.npy"
        with path_src.open("xb") as f:
            np.save(f, src, allow_pickle=False)
        descriptions[key]["array"] = {"path": path_src.name, "sha256": file_sha256(path_src)}
    meta = dict(
        world_version=WORLD_VERSION,
        split="mechanism",
        edge_balance_tolerance=BALANCE_TOLERANCE,
        interventions=descriptions,
        protocol=file_sha256(DEV),
        revision=args.revision,
        seed=args.seed,
        world=args.world,
        motion=args.motion,
        scenario=args.scenario,
        parent=c.parent_digest,
        dynamics=before[0],
        frozen=before[1],
        window_steps=[ONSET, RELEASE],
        intervention_only=True,
        device=args.device,
        summation=type(mode).__name__,
        torch=str(torch.__version__),
        episodes=file_sha256(path),
        first_episode=episodes[0],
        n=n,
        seconds=time.monotonic() - start,
        **check,
    )
    h = write_new(args.out / "manifest.json", meta)
    if args.trace:
        torch.save(data, args.out / "trace.pt")
    print("PAIRS", h, round(meta["seconds"], 2), check["onset_max_distance_m"])
    print(
        "OBSERVED",
        json.dumps(
            {
                arm: [row["summary"][args.scenario][k] for k in ("success", "collision", "miss")]
                for arm, row in check["effects"].items()
            }
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--narrow", type=Path)
    parser.add_argument("--vectors", type=Path)
    parser.add_argument("--world", choices=["wind", "v1compat"], default="wind")
    parser.add_argument("--motion", choices=["curved", "wander"], default="wander")
    parser.add_argument("--scenario", choices=["normal", "occlusion"], default="occlusion")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--offset", type=int, default=1000)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--trace", action="store_true")
    run(parser.parse_args())
