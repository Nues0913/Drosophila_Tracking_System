"""Matched closed-loop perturbations and same-trajectory probes on frozen VO2."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.eval.runner import run_episodes, to_records
from flytrack_v2.interfaces import policy_step
from flytrack_v3.circuit import GRAPH, fingerprint, load_circuit, observations
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.deterministic import MatchedInference
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY, decode
from scripts.v3.circuit_intervene import evaluate_pairs, identical_inputs
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings, simulation
from scripts.v3.odor_timing import CELLS, EPS, START, STOP, N, Trace, classify, save

ARMS = ("intact", "sham", "odor_mean", "wind_mean", "both_mean", "weak", "zero")
FOLLOW = 20
RUN = 5
DELAYS = (1, 5, 10, 20)


def grid(seed, cell, smoke=False):
    n = 2 if smoke else N
    offset = 99000 + cell * 100 if smoke else 91000 + cell * 1000
    seeds = episode_numbers(settings()[0], "mechanism", seed, offset, n)
    return seeds * 2, ["occlusion"] * n + ["normal"] * n


def alter(obs, n):
    """Laboratory manipulation before the original sensory encoder."""
    odor = obs["odor"].clone()
    wind = obs["wind"].clone()
    if len(odor) != len(ARMS) * n or len(wind) != len(odor):
        raise ValueError("wrong sensor intervention batch")
    for i, arm in enumerate(ARMS):
        at = slice(i * n, (i + 1) * n)
        if arm in ("odor_mean", "both_mean"):
            odor[at] = odor[at].mean(dim=1, keepdim=True)
        if arm in ("wind_mean", "both_mean"):
            wind[at] = wind[at].mean(dim=1, keepdim=True)
        if arm == "weak":
            odor[at] /= 3
        if arm == "zero":
            odor[at] = 0
    return {**obs, "odor": odor, "wind": wind}


def first(mask, start):
    if start + RUN > len(mask):
        return None
    matches = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(mask[start:], RUN).all(1))
    return int(start + matches[0]) if len(matches) else None


def events(traj):
    """Use only the intact trajectory, without inspecting terminal classes."""
    out = []
    for i, live in enumerate(traj["live"]):
        end = min(STOP, int(live.sum()))
        d, b, velocity = (traj[k][i, :end] for k in ("d", "bearing", "closing"))
        aligned = abs(b) <= np.pi / 4
        near = aligned & (d <= 0.65)
        onset = first(~aligned, START)
        times = dict(
            approach=first(near & (velocity >= 0.03), START),
            retreat=first(near & (velocity <= -0.03), START),
            distant=first(aligned & (d >= 1.2) & (d <= 2.0), START),
            deviation=onset,
        )
        if onset is not None:
            times["recovery"] = first(aligned, onset + RUN)
        for kind, t in times.items():
            if t is not None:
                out.append(dict(row=i, t=t, kind=kind, n=min(FOLLOW, end - t)))
    return out


class SensoryExperiment:
    """Only the assigned observation and the row's own state reach the policy."""

    def __init__(self, p, n):
        self.p, self.n = p, n

    def reset(self, batch, device):
        if batch != self.n * len(ARMS):
            raise ValueError("invalid layout")
        self.sensory = self.p.initial_sensory_state(batch, device)
        self.voltage = self.p.initial_central_state(batch, device)
        self.history = []
        self.inputs = []
        self.same = torch.tensor(True, device=device)
        self.live = torch.ones(self.n, dtype=torch.bool, device=device)

    def act(self, obs, reset_mask):
        p, n = self.p, self.n
        tick = len(self.inputs)
        obs = observations(obs, p.contract)
        if tick <= START:
            # Check the terminal transition before excluding later episodes,
            # whose automatic reset seeds differ across intervention arms.
            if reset_mask is not None:
                self.same &= identical_inputs(reset_mask, self.live, n)
                self.live &= ~reset_mask[:n]
            for value in obs.values():
                self.same &= identical_inputs(value, self.live, n)
        frame = alter(obs, n) if START <= tick < STOP else obs
        k = self.sensory.odor_K
        step, self.sensory, code = policy_step(p, frame, self.sensory, self.voltage, reset_mask)
        if START <= tick < STOP:
            self.history.append((self.voltage[:n].clone(), k[:n].clone(), code[:n].clone()))
        self.inputs.append(
            (
                obs["odor"][:n].clone(),
                obs["wind"][:n].clone(),
                code[:n, p.encoder.chemical_columns].clone(),
            )
        )
        self.voltage = step.central_state
        self.features = step.aux["dn_rates"]
        return step.dist.mode()


def check_blocks(rows, trace, ids, xy, world):
    n = len(ids)
    checks = evaluate_pairs(rows, trace, xy, ARMS, ids)
    del checks["effects"]
    # These comparisons precede any selection by episode duration or event type.
    for value in trace.values():
        if not torch.equal(value[:n], value[n : 2 * n]):
            raise ValueError("sham trajectory mismatch")
        if world == "v1compat":
            group = value.reshape(len(ARMS), n, *value.shape[1:])
            if not torch.equal(group[0], group[3]) or not torch.equal(group[2], group[4]):
                raise ValueError("wind has an effect in Puff")
    m = n // 2
    live = trace["live"][:m, : START + 1]
    if not torch.equal(live, trace["live"][m:n, : START + 1]):
        raise ValueError("normal and occluded survival differs before the fork")
    valid = live[:, START]
    ref = np.asarray(xy)[:n]
    position = np.linalg.norm(ref[:m] - ref[m:], axis=1)[valid.numpy()]
    a = trace["command"][:m, :START]
    b = trace["command"][m:n, :START]
    checks["normal_prefix_max"] = float((a - b).abs()[live[:, :START]].max())
    checks["normal_position_max"] = float(position.max(initial=0))
    if checks["normal_prefix_max"] > EPS or checks["normal_position_max"] > 0.01:
        raise ValueError("normal and occluded episodes differ before the fork")
    return checks


def collect(circuit, seed, cell, args):
    ids, labels = grid(seed, cell, args.smoke)
    n = len(ids)
    world, motion = CELLS[cell]
    p = circuit.policy
    sim = simulation(p.contract, world, motion, labels * len(ARMS), args.device)
    actor = SensoryExperiment(p, n)
    recorder = Trace(sim, actor)
    outcome = run_episodes(recorder, actor, ids * len(ARMS), 1200, snapshot_step=START)
    records = to_records(
        outcome,
        [dict(scenario=s) for s in labels * len(ARMS)],
        run_id="cue-study",
        variant="VO2",
        train_seed=seed,
        world=world,
        motion=motion,
        artifact_sha256=circuit.parent_digest,
        commit=args.revision,
    )
    data = recorder.finish(records)
    if not actor.same.item():
        raise ValueError("sensor prefix mismatch")
    checks = check_blocks(records, data, ids, outcome.snapshot_xy, world)
    for i, r in enumerate(records):
        r["outcome"], r["event_step"] = classify(r, data["after_d"][i].numpy())
    predicted = decode(p, data["x"].flatten(0, 1).to(args.device)).cpu().reshape_as(data["command"])
    checks["decode"] = float((predicted - data["command"]).abs()[data["live"]].max())
    if not checks["decode"] <= EPS:
        raise ValueError("original DN reconstruction failed")
    intact = {k: v[:n].numpy() for k, v in data.items()}
    for name, values in zip(
        ("odor", "wind", "chemical"), zip(*actor.inputs, strict=True), strict=True
    ):
        intact[name] = torch.stack(values, 1).cpu().numpy()
        intact[name][~intact["live"]] = 0
    return records, checks, intact, actor.history


def window(group):
    ids = np.asarray([e["row"] for e in group])
    t = np.asarray([e["t"] for e in group])
    ticks = t[None, :] + np.arange(FOLLOW)[:, None]
    valid = np.arange(FOLLOW)[:, None] < np.array([e["n"] for e in group])
    return ids, t, np.where(valid, ticks, t), valid


def replay(p, group, data, history):
    ids, t, safe, valid = window(group)
    state, k = (
        torch.stack([history[t0 - START][j][i] for i, t0 in zip(ids, t, strict=True)])
        for j in (0, 1)
    )
    real = torch.stack([h[2] for h in history])[safe - START, ids]
    arrays, err, _ = probe(p, data, ids, safe, valid, state, k, real, alter)
    return arrays, err


def probe(p, data, ids, safe, valid, state, k, real, transform):
    """Replay a common visual history, independently advancing each receptor and core."""
    n = len(ids)
    device = p.log_std.device
    live = torch.as_tensor(valid, device=device)

    def read(name):
        return torch.as_tensor(data[name][ids, safe], device=device)

    times = len(ARMS)
    sensory = p.initial_sensory_state(n * times, device)._replace(odor_K=k.repeat(times, 1, 1))
    v = state.repeat(times, 1)
    # Reuse observed visual features. The auxiliary uniform frame below never enters
    # the core: only the independently recomputed receptor columns are retained.
    blank = torch.full((n * times, 2, p.contract.n_ommatidia), 0.5, device=device)
    odor, wind, flags = read("odor"), read("wind"), read("valid")
    controls = []
    command = []
    rates = []
    cols = p.encoder.chemical_columns
    for j in range(FOLLOW):
        obs = dict(
            odor=odor[j].repeat(times, 1),
            wind=wind[j].repeat(times, 1),
            valid=flags[j].repeat(times, 1),
            vision=blank,
        )
        sensed, sensory = p.sense(transform(obs, n), sensory)
        controls.append(sensed[:, cols].reshape(times, n, -1))
        x = real[j].repeat(times, 1)
        x[:, cols] = sensed[:, cols]
        step = p.forward_code(x, v)
        v = step.central_state
        command.append(step.dist.mode().reshape(times, n, 2))
        rates.append(step.aux["dn_rates"].reshape(times, n, 10))
    a, d = torch.stack(command).transpose(1, 2), torch.stack(rates).transpose(1, 2)
    receptors = torch.stack(controls).transpose(1, 2)
    err = {
        "replay": (a[:, :, 0] - read("command")).abs()[live].max().item(),
        "chem": (receptors[:, :, 0] - real[:, :, cols]).abs()[live].max().item(),
        "decode": (decode(p, d.flatten(0, 2)).reshape_as(a) - a).abs()[live].max().item(),
    }
    if (
        not all(v <= EPS for v in err.values())
        or not torch.equal(a[:, :, 0], a[:, :, 1])
        or not torch.equal(d[:, :, 0], d[:, :, 1])
    ):
        raise ValueError(f"invalid replay: {err}")
    for z in (real, a, d):
        z[~live] = 0
    return (
        {
            key: x.cpu().numpy()
            for key, x in dict(
                start=state,
                k=k,
                code=real.transpose(0, 1),
                command=a.transpose(0, 1),
                rates=d.transpose(0, 1),
            ).items()
        },
        err,
        receptors,
    )


@torch.no_grad()
def cell_run(circuit, seed, cell, args):
    p = circuit.policy
    start = time.monotonic()
    before = fingerprint(p.state_dict())
    p.refresh_rest_state(full=True)
    rows, checks, traj, history = collect(circuit, seed, cell, args)
    selected = events(traj)
    if args.smoke:
        for i in np.flatnonzero(traj["live"][:, START + FOLLOW - 1]):
            selected.append(dict(row=int(i), kind="smoke", t=START, n=FOLLOW))
    if not selected:
        raise ValueError("empty event selection")
    parts = [replay(p, selected[j : j + 24], traj, history) for j in range(0, len(selected), 24)]
    arrays = {k: np.concatenate([x[k] for x, _ in parts]) for k in parts[0][0]}
    errors = {k: max(part[k] for _, part in parts) for k in parts[0][1]}
    if CELLS[cell][0] == "v1compat":
        for z in (arrays["command"], arrays["rates"]):
            np.testing.assert_array_equal(z[:, :, 0], z[:, :, 3])
            np.testing.assert_array_equal(z[:, :, 2], z[:, :, 4])
    if before != fingerprint(p.state_dict()):
        raise ValueError("changed policy")
    out = args.out / f"seed{seed}-{cell}"
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        world_version=WORLD_VERSION,
        study="cue-study",
        seed=seed,
        cell=cell,
        smoke=args.smoke,
        revision=args.revision,
        parent=circuit.parent_digest,
        weights=before,
        graph=GRAPH,
        protocol=file_sha256(DEV),
        rows=rows,
        arms=ARMS,
        events=selected,
        checks=checks,
        errors=errors,
        trajectory=save(out / "trajectory.npz", traj),
        replay=save(out / "replay.npz", arrays),
        device=args.device,
        torch=str(torch.__version__),
        seconds=time.monotonic() - start,
    )
    digest = write_new(out / "manifest.json", meta)
    print(
        "VERIFIED",
        out.name,
        digest,
        len(selected),
        round(meta["seconds"], 1),
        max(errors.values()),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--revision", required=True)
    cli.add_argument("--seed", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    cli.add_argument("--cell", type=int, nargs="+", choices=range(4), default=list(range(4)))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if len(args.revision) != 40 or set(args.revision) - set("0123456789abcdef"):
        raise ValueError("expected git SHA")
    torch.set_num_threads(1)
    with torch.no_grad(), MatchedInference() if args.device == "cuda" else ScipyInference():
        for seed in args.seed:
            c = load_circuit(args.models, REGISTRY, "VO2", seed, args.device)
            for cell in args.cell:
                print("BEGIN", seed, cell, flush=True)
                cell_run(c, seed, cell, args)
