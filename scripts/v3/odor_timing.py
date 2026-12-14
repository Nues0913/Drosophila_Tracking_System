"""Matched VO2 rollouts and post-episode interventions on the same observation stream."""

import argparse
import re
import time
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.contracts import SUCCESS_RULE
from flytrack_v2.eval.runner import run_episodes, to_records
from flytrack_v2.interfaces import policy_step
from flytrack_v3.chemistry import DETECT
from flytrack_v3.circuit import GRAPH, fingerprint, load_circuit, observations
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.deterministic import MatchedInference
from flytrack_v3.diagnostics import Recorder
from flytrack_v3.lesions import Perturbation, absolute_weights, feedback_sets
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY, decode
from scripts.v3.circuit_io import write_file, write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings, simulation

CELLS = (("wind", "curved"), ("wind", "wander"), ("v1compat", "curved"), ("v1compat", "wander"))
START, STOP, PAST, POST = 160, 760, 20, 40
N = 16
EPS = 2e-5
CHANNELS = ("intact", "central_low", "orn_low", "low", "sham")
CONTROLS = (3901, 3902, 3903)


def grid(seed, cell, smoke=False):
    offset = 89000 + 100 * cell if smoke else 81000 + 1000 * cell
    n = 2 if smoke else N
    ids = episode_numbers(settings()[0], "mechanism", seed, offset, n)
    return ids * 2, ["occlusion"] * n + ["normal"] * n


def classify(row, distance):
    if row["collision"]:
        if row["contact"] == "none":
            raise ValueError("missing contact type")
        return row["contact"], row["steps"] - 1
    if row["steps"] != 1200:
        raise ValueError("censored record without contact")
    far = np.flatnonzero(distance > SUCCESS_RULE.distance_m)
    if len(far) != 1200 - round(row["within_distance_fraction"] * 1200):
        raise ValueError("distance classification mismatch")
    if row["success"]:
        return "success", None
    return ("too_far", int(far[240])) if len(far) > 240 else ("other", None)


def odor_detected(odor):
    """Promote raw readings before comparing with the teacher's double threshold."""
    return np.asarray(odor, dtype=np.float64).max(-1) > DETECT


def odor_events(odor, valid, live):
    good = live & valid & np.isfinite(odor).all(-1)
    detected = odor_detected(odor)
    level = odor.mean(-1)
    events = {}
    for t in range(START + PAST, min(len(live), STOP) - POST + 1):
        if not good[t - PAST : t + 1].all():
            continue
        if (level[t - PAST : t] >= 0.45).all():
            events.setdefault("strong", t)
        if good[t : t + 5].all():
            if detected[t - 5 : t].all() and not detected[t : t + 5].any():
                events.setdefault("loss", t)
            if not detected[t - 5 : t].any() and detected[t : t + 5].all():
                events.setdefault("return", t)
    return events


def anchors(rows, obs):
    """All outcome-conditioned selection is downstream of the completed episodes."""
    n = len(rows) // 2
    selected = []
    for i, r in enumerate(rows):
        valid = obs["valid"][i, :, 2] > 0
        for kind, t in odor_events(obs["odor"][i], valid, obs["live"][i]).items():
            selected.append(dict(kind=kind, row=i, t=t, source=i))
        end = r["event_step"]
        if end is None or end < START + PAST + POST - 1 or end >= STOP:
            continue
        t = end + 1 - POST
        selected.append(dict(kind="end", row=i, t=t, source=i))
        for k in range(1, n):
            j = i // n * n + (i + k) % n
            if rows[j]["outcome"] == "success":
                selected.append(dict(kind="success_at_end", row=j, t=t, source=i))
                break
        if i < n and obs["live"][i + n, end]:
            selected.append(dict(kind="visible_at_end", row=i + n, t=t, source=i))
    return selected


class RecordActor:
    """The acting circuit accepts observations and reset masks only."""

    def __init__(self, p):
        self.p = p

    def reset(self, batch, device):
        self.sensory = self.p.initial_sensory_state(batch, device)
        self.voltage = self.p.initial_central_state(batch, device)
        self.hist = []
        self.odor = []

    def act(self, obs, reset_mask):
        p = self.p
        obs = observations(obs, p.contract)
        k, voltage = self.sensory.odor_K, self.voltage
        result, self.sensory, code = policy_step(p, obs, self.sensory, voltage, reset_mask)
        self.features = result.aux["dn_rates"]
        self.voltage = result.central_state
        if START <= len(self.odor) < STOP:
            self.hist.append((voltage, k, code))
        self.odor.append(obs["odor"].clone())
        return result.dist.mode()


class Trace(Recorder):
    def step(self, action):
        result = super().step(action)
        distance = result.info["score_distance_m"]
        if distance.dtype != torch.float64:
            raise ValueError("expected the unrounded scoring distance")
        self.trace[-1]["after_d"] = distance.clone()
        return result


def collect(circuit, seed, cell, smoke, revision):
    p = circuit.policy
    world, motion = CELLS[cell]
    ids, labels = grid(seed, cell, smoke)
    n = len(ids) // 2
    sim = simulation(p.contract, world, motion, labels, p.log_std.device)
    actor = RecordActor(p)
    recorder = Trace(sim, actor)
    run = run_episodes(recorder, actor, ids, 1200, snapshot_step=START)
    rows = to_records(
        run,
        [dict(scenario=x) for x in labels],
        run_id="odor-timing",
        variant="VO2",
        train_seed=seed,
        world=world,
        motion=motion,
        artifact_sha256=circuit.parent_digest,
        commit=revision,
    )
    data = recorder.finish(rows)
    data["odor"] = torch.stack(actor.odor, 1).cpu()
    data["odor"][~data["live"]] = 0
    if [r["episode_seed"] for r in rows] != ids:
        raise ValueError("episode order mismatch")
    for i, r in enumerate(rows):
        r["outcome"], r["event_step"] = classify(r, data["after_d"][i].numpy())
    pre = data["live"][:n, :START] & data["live"][n:, :START]
    err = (data["command"][:n, :START] - data["command"][n:, :START]).abs()[pre].max().item()
    xy = np.asarray(run.snapshot_xy)
    survived = data["live"][:n, START] & data["live"][n:, START]
    diff = np.linalg.norm(xy[:n] - xy[n:], axis=1)[survived.numpy()]
    if (
        err > EPS
        or diff.max(initial=0) > 0.01
        or not torch.equal(data["live"][:n, : START + 1], data["live"][n:, : START + 1])
    ):
        raise ValueError(f"prefix mismatch: {err}, {diff.max(initial=0)}")
    stats = dict(prefix_max=err, position_max=float(diff.max(initial=0)), onset_pairs=len(diff))
    return sim, rows, {k: v.numpy() for k, v in data.items()}, actor.hist, stats


def counterfactual(p, code, odor, valid, k):
    """Advance the unmodified receptor twice, copying just its ORN columns into replay."""
    batch = code.shape[1]
    device = code.device
    # Vision is independent of ORN adaptation. Discard the dummy visual output;
    # all replayed visual and wind features come from the original trajectory.
    sensory = p.initial_sensory_state(batch * 2, device)._replace(odor_K=k.repeat(2, 1, 1))
    obs = dict(
        vision=torch.full((batch * 2, 2, p.contract.n_ommatidia), 0.5, device=device),
        wind=torch.zeros(batch * 2, 2, device=device),
        valid=torch.ones(batch * 2, 4, device=device),
    )
    start = p.encoder.chemical_columns.start
    columns = slice(start, start + 2 * p.encoder.layout.odor_channels)
    low = code.clone()
    control = []
    for j, o in enumerate(odor):
        obs["odor"] = torch.cat((o, o / 3 if j < PAST else o))
        obs["valid"][:, 2] = valid[j].repeat(2)
        current, sensory = p.sense(obs, sensory)
        high, alt = current[:, columns].chunk(2)
        control.append(high)
        low[j, :, columns] = alt
    return low, (torch.stack(control) - code[:, :, columns]).abs().amax(-1)


def compose(full, low, full_state, low_state):
    return (
        torch.cat((full, full, low, low, full)),
        torch.cat((full_state, low_state, full_state, low_state, full_state)),
    )


def limits(sim, actions, previous):
    result = []
    for command in actions:
        previous = sim._clip(command, previous)
        result.append(previous)
    return torch.stack(result)


def central_interventions(p, pair, code, operators):
    """Compare two voltages under the intact receptor code; no changes to acting policy."""
    start = pair.clone()
    changes = {}
    shared = code.repeat(1, 2, 1)
    for key, op in operators.items():
        v = start
        values = []
        for x in shared:
            command, v, _ = op.advance(p, x, v)
            values.append(command)
        changes[key] = torch.stack(values)
    # Hold all subsequent currents equal to the high history. Then the voltage
    # difference at each DN decays analytically, including all five substeps.
    nodes = p.readout.node_indices
    tau = p.core.time_constants()[p.core.node_type[nodes]]
    high, low = start[:, nodes].chunk(2)
    delta = low - high
    passive = []
    v = start.chunk(2)[0]
    for j, x in enumerate(code, 1):
        v = p.forward_code(x, v).central_state
        shifted = v[:, nodes] + delta * torch.exp(-j * p.contract.control_dt / tau)
        rates = p.core.rates(torch.cat((v[:, nodes], shifted)))
        passive.append(p._distribution(p.readout(rates)).mode())
    changes["passive"] = torch.stack(passive)
    return changes


def replay(p, sim, windows, hist, data):
    device = p.log_std.device
    idx = np.asarray([w["row"] for w in windows])
    cut = np.asarray([w["t"] for w in windows])
    ticks = cut[None, :] + np.arange(-PAST, POST)[:, None]
    gather = ticks - START
    voltage, k = [
        torch.stack([hist[t][a][i] for t, i in zip(gather[0], idx, strict=True)]) for a in (0, 1)
    ]
    code = torch.stack([h[2] for h in hist])[gather, idx]

    def read(key):
        return torch.as_tensor(data[key][idx, ticks], device=device)

    live = read("live")
    if not live[: PAST + 1].all():
        raise ValueError("invalid history crosses an episode boundary")
    code[~live] = 0
    low_code, orn_error = counterfactual(p, code, read("odor"), read("valid")[:, :, 2], k)
    v = voltage.repeat(2, 1)
    active = []
    for j in range(PAST):
        step = p.forward_code(torch.cat((code[j], low_code[j])), v)
        v = step.central_state
        active.append(step.dist.mode().view(2, len(idx), 2))
    active = torch.stack(active)
    boundary = v.clone()
    commands = []
    for j in range(PAST, PAST + POST):
        if j == PAST:
            x, v = compose(code[j], low_code[j], *boundary.chunk(2))
        else:
            x = torch.cat([code[j], code[j], low_code[j], low_code[j], code[j]])
        step = p.forward_code(x, v)
        v = step.central_state
        commands.append(step.dist.mode().view(len(CHANNELS), len(idx), 2))
    commands = torch.stack(commands)
    native = torch.cat((active[:, 0], commands[:, 0]))
    limits_all = limits(sim, commands, read("applied")[PAST - 1].expand_as(commands[0]))
    feedback = feedback_sets(p.graph, "EPG", CONTROLS, absolute=absolute_weights(p))
    ops = {name: Perturbation.create(p, **params) for name, params in feedback.items()}
    ops["restore"] = Perturbation.create(p)
    checks = central_interventions(p, boundary, code[PAST:], ops)
    natural = read("command")
    keep = live[PAST:]
    expected = torch.cat((commands[:, 0], commands[:, 1]), dim=1)
    err = {
        "orn": orn_error[live].max().item(),
        "replay": (natural - native).abs()[live].max().item(),
        "applied": (limits_all[:, 0] - read("applied")[PAST:]).abs()[keep].max().item(),
        "sham": (commands[:, 0] - commands[:, 4]).abs().max().item(),
        "restore": (checks["restore"] - expected).abs().max().item(),
        "passive_ref": (checks["passive"][:, : len(idx)] - commands[:, 0]).abs().max().item(),
        "decode": (decode(p, read("x").flatten(0, 1)).view_as(natural) - natural)
        .abs()[live]
        .max()
        .item(),
    }
    if not all(v <= EPS for v in err.values()):
        raise ValueError(f"replay check failed {err}")
    outputs = dict(
        start=voltage,
        code=code.transpose(0, 1),
        k=k,
        active=active.permute(2, 0, 1, 3),
        motion=commands.permute(2, 0, 1, 3),
        limited=limits_all.permute(2, 0, 1, 3),
    )
    for key, value in checks.items():
        outputs[key] = (value[:, : len(idx)] - value[:, len(idx) :]).transpose(0, 1)
    for key in ("motion", "limited", *checks):
        outputs[key][~keep.T] = 0
    return (
        {k: v.cpu().numpy() for k, v in outputs.items()},
        err,
        {k: v.description for k, v in ops.items()},
    )


def save(path, arrays):
    if any(not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("non-finite measurements")
    return write_file(path, lambda f: np.savez_compressed(f, **arrays))


@torch.no_grad()
def run_cell(circuit, seed, cell, args):
    start = time.monotonic()
    p = circuit.policy
    before = fingerprint(p.state_dict())
    p.refresh_rest_state(full=True)
    sim, rows, data, hist, stats = collect(circuit, seed, cell, args.smoke, args.revision)
    selected = anchors(rows, data)
    if args.smoke:
        selected.extend(
            dict(kind="pilot", row=i, t=START + PAST, source=i)
            for i in range(len(rows))
            if data["live"][i, START + PAST]
        )
    if not selected:
        raise ValueError("no natural events for replay")
    values, errors, cuts = replay(p, sim, selected, hist, data)
    if before != fingerprint(p.state_dict()):
        raise ValueError("model changed")
    out = args.out / f"seed{seed}-{cell}"
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        world_version=WORLD_VERSION,
        study="odor-timing",
        revision=args.revision,
        protocol=file_sha256(DEV),
        smoke=args.smoke,
        parent=circuit.parent_digest,
        weights=before,
        graph=GRAPH,
        seed=seed,
        cell=cell,
        world=CELLS[cell][0],
        motion=CELLS[cell][1],
        channels=CHANNELS,
        rows=rows,
        windows=selected,
        cuts=cuts,
        errors=errors,
        **stats,
        trajectory=save(out / "trajectory.npz", data),
        replay=save(out / "replay.npz", values),
        torch=str(torch.__version__),
        device=str(p.log_std.device),
        seconds=time.monotonic() - start,
    )
    h = write_new(out / "manifest.json", meta)
    print(
        "VERIFIED",
        out.name,
        h,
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
    cli.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    cli.add_argument("--seed", type=int, nargs="+", default=list(range(1, 6)), choices=range(1, 6))
    cli.add_argument("--cell", type=int, nargs="+", default=list(range(4)), choices=range(4))
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("need V3 snapshot SHA")
    torch.set_num_threads(1)
    with torch.no_grad(), MatchedInference() if args.device == "cuda" else ScipyInference():
        for seed in args.seed:
            circuit = load_circuit(args.models, REGISTRY, "VO2", seed, device=args.device)
            for cell in args.cell:
                print("BEGIN", seed, cell, flush=True)
                run_cell(circuit, seed, cell, args)
