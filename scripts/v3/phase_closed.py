"""Step 1 paired 60 s rollouts. Only the laboratory changes completed DN commands."""

from collections import deque

import numpy as np
import torch
from flytrack_v2.eval.runner import jsonable, run_episodes, to_records
from flytrack_v2.interfaces import reset_rows
from flytrack_v3.circuit import fingerprint, observations
from flytrack_v3.lesions import Perturbation

from scripts.v3.circuit_audit import decode
from scripts.v3.circuit_intervene import identical_inputs
from scripts.v3.circuit_io import write_file, write_new
from scripts.v3.circuit_world import simulation
from scripts.v3.odor_timing import CELLS, EPS, START, STOP, Trace, classify
from scripts.v3.phase_common import SPEEDS, arms, numbers, operator

LAG = 20


def intervene(current, history, labels):
    """[condition, row, axis]. Each delayed coordinate comes from its own native history."""
    if (
        current.ndim != 3
        or current.shape[0] != len(labels)
        or current.shape != history.shape
        or current.shape[2] != 2
    ):
        raise ValueError("bad intervention schedule")
    sent = current.clone()
    for j, name in enumerate(labels):
        if name in SPEEDS:
            sent[j, :, 0] = SPEEDS[name]
        elif name in ("speed_lag", "turn_lag"):
            axis = 0 if name == "speed_lag" else 1
            sent[j, :, axis] = history[j, :, axis]
    return sent


class Conditions:
    def __init__(self, p, model, block, n, match):
        names = arms(model, block)
        # Keep an ordinary arm first for baseline, and the unmasked rescue first in a lesion run.
        self.labels = names if block == "baseline" else (names[-1], *names[:-1])
        self.ops = [operator(p, model, k, match) for k in self.labels]
        self.p, self.block, self.n = p, block, n
        if block != "baseline" and not all(isinstance(op, Perturbation) for op in self.ops):
            raise ValueError("missing control")

    def reset(self, batch, device):
        if batch != len(self.labels) * self.n:
            raise ValueError("batch")
        self.sensory = self.p.initial_sensory_state(batch, device)
        self.initial = self.p.initial_central_state(batch, device)
        self.voltage = self.initial
        self.past = deque(maxlen=LAG)
        self.samples = []
        self.live = torch.ones(self.n, dtype=torch.bool, device=device)
        self.same = torch.tensor(True, device=device)

    def act(self, obs, reset_mask):
        p, n, t = self.p, self.n, len(self.samples)
        obs = observations(obs, p.contract)
        if t <= START:
            if reset_mask is not None:
                self.same &= identical_inputs(reset_mask, self.live, n)
                self.live &= ~reset_mask[:n]
            for value in obs.values():
                self.same &= identical_inputs(value, self.live, n)
        if reset_mask is not None:
            self.sensory = p.reset_sensory_state(self.sensory, reset_mask)
            self.voltage = reset_rows(self.voltage, self.initial, reset_mask)
        code, self.sensory = p.sense(obs, self.sensory)
        active = START <= t < STOP
        if active and self.block != "baseline":
            outputs = [
                op.advance(p, x, v)
                for op, x, v in zip(self.ops, code.split(n), self.voltage.split(n), strict=True)
            ]
            native, self.voltage, self.features = [
                torch.cat(items) for items in zip(*outputs, strict=True)
            ]
        else:
            sham_start = self.voltage[n : 2 * n]
            step = p.forward_code(code, self.voltage)
            native, self.voltage, self.features = (
                step.dist.mode(),
                step.central_state,
                step.aux["dn_rates"],
            )
            if active:
                # Independent no-op on the sham rows, including the five substeps.
                alt = self.ops[1].advance(p, code[n : 2 * n], sham_start)
                native[n : 2 * n], self.voltage[n : 2 * n], self.features[n : 2 * n] = alt
        raw = native.view(len(self.labels), n, 2)
        command = (
            intervene(raw, self.past[0], self.labels).flatten(0, 1)
            if active and self.block == "baseline"
            else native
        )
        self.past.append(raw)
        self.samples.append((obs["odor"][:n].clone(), obs["wind"][:n].clone(), native))
        return command


def validate_rows(p, actor, rows, d, xy, ids):
    n = len(ids)
    labels = actor.labels
    k = len(labels)
    if not bool(actor.same) or [r["episode_seed"] for r in rows] != ids * k:
        raise ValueError("pairing failed")
    positions = np.asarray(xy, dtype=np.float64).reshape(k, n, 2)
    live = d["live"][:, START].reshape(k, n)
    if not live[0].any() or not torch.equal(live, live[0].expand_as(live)):
        raise ValueError("no common exposure")
    valid = live.numpy()
    if not np.isfinite(positions).all():
        raise ValueError("bad snapshot")
    delta = float(np.linalg.norm(positions - positions[:1], axis=2)[valid].max())
    if delta > 0.01:
        raise ValueError("pre-fork position mismatch")
    baseline = actor.block == "baseline"
    for key, value in d.items():
        if baseline and not torch.equal(value[:n], value[n : 2 * n]):
            raise ValueError("sham changed " + key)
        prefix = value[:, :START].reshape(k, n, START, *value.shape[2:])
        if not torch.equal(prefix, prefix[0].expand_as(prefix)):
            raise ValueError("non-identical prefix " + key)
    if baseline and rows[:n] != rows[n : 2 * n]:
        raise ValueError("different sham rows")
    for key in ("live", "command", "x", "tracked", "contact"):
        if not torch.equal(d[key][: n // 2, :START], d[key][n // 2 : n, :START]):
            raise ValueError("normal and hidden prefix " + key)
    normal_gap = float(
        np.linalg.norm(positions[0, : n // 2] - positions[0, n // 2 :], axis=1)[
            valid[0, : n // 2]
        ].max(initial=0)
    )
    if normal_gap > 0.01:
        raise ValueError("normal prefix positions")
    odor, wind, native = [torch.stack(xs, 1).cpu() for xs in zip(*actor.samples, strict=True)]
    actor.samples.clear()
    real = d["live"]
    native[~real] = 0
    for v in (odor, wind):
        v[~real[:n]] = 0
    if not all(x.isfinite().all() for x in (native, odor, wind)):
        raise ValueError("nonfinite measurements")
    expected = native.clone()
    for j, label in enumerate(labels):
        zone = slice(j * n, (j + 1) * n)
        if label in SPEEDS:
            expected[zone, START:STOP, 0] = SPEEDS[label]
        if label in ("speed_lag", "turn_lag"):
            axis = int(label == "turn_lag")
            expected[zone, START:STOP, axis] = native[zone, START - LAG : STOP - LAG, axis]
    expected[~real] = 0
    if not torch.equal(d["command"], expected):
        raise ValueError("nonlocal or wrong coordinate intervention")
    # Decode all ten specified DN activities independently of the forward readout.
    err = 0.0
    for x, raw, mask in zip(d["x"].split(n), native.split(n), real.split(n), strict=True):
        pred = decode(p, x.flatten(0, 1).to(p.log_std.device)).cpu().reshape_as(raw)
        err = max(err, float((pred - raw).abs()[mask].max()))
    if not err <= EPS:
        raise ValueError("independent decode mismatch")
    diag = {key: v[:n] for key, v in d.items()}
    diag.update(odor=odor, wind=wind)
    latent = p.readout(d["x"][:n].flatten(0, 1).to(p.log_std.device)).cpu().view(n, -1, 2)
    latent[~real[:n]] = 0
    diag["latent"] = latent
    for i, r in enumerate(rows):
        hit, at = classify(r, d["after_d"][i].numpy())
        r.update(
            arm=labels[i // n],
            outcome=hit,
            event_step=at,
            window_hits=int(d["tracked"][i, START:STOP].sum()),
            valid_start=bool(real[i, START]),
        )
    return diag, dict(
        paired=True,
        sham=baseline,
        decode_error=err,
        max_separation_m=delta,
        visible_gap_m=normal_gap,
        exposed=int(live[0].sum()),
        snapshot=positions[0].tolist(),
        reference=fingerprint(diag),
    )


@torch.no_grad()
def closed(p, info, match, cell, block, out, revision, smoke=False):
    seq = numbers("closed", cell, smoke)
    ids = seq * 2
    n = len(ids)
    world, motion = CELLS[cell]
    labels = ["occlusion"] * len(seq) + ["normal"] * len(seq)
    actor = Conditions(p, info["model"], block, n, match)
    count = len(actor.labels)
    sim = simulation(p.contract, world, motion, labels * count, p.log_std.device)
    recorder = Trace(sim, actor)
    run = run_episodes(recorder, actor, ids * count, 1200, snapshot_step=START)
    rows = to_records(
        run,
        [dict(scenario=s) for s in labels * count],
        run_id="mechanism",
        variant="VO2" if info["model"].endswith("v") else "VO3",
        train_seed=1,
        world=world,
        motion=motion,
        artifact_sha256=info["parameters"]["dynamics"],
        commit=revision,
    )
    d = recorder.finish(rows)
    diag, proof = validate_rows(p, actor, rows, d, run.snapshot_xy, ids)
    base = {
        key: value
        for key, value in sim._state.items()
        if key in ("pose", "target", "puff_xy", "wind")
    }
    if not all(torch.isfinite(v).all() for v in base.values()) or "puff_xy" not in base:
        raise ValueError("invalid simulator state")
    sim.release_rollout_graphs()
    table = write_new(out / "episodes.json", jsonable(rows))
    trace = None
    if block == "baseline":
        trace = write_file(
            out / "reference.npz",
            lambda stream: np.savez_compressed(stream, **{k: v.numpy() for k, v in diag.items()}),
        )
    # Publish compact, independently testable tracking, exposure and contact records for all arms.
    points = {key: d[key].numpy() for key in ("live", "contact", "tracked", "after_d")}
    audit = write_file(out / "timelines.npz", lambda stream: np.savez_compressed(stream, **points))
    return dict(
        cell=cell,
        world=world,
        motion=motion,
        labels=actor.labels,
        count=len(rows),
        proof=proof,
        masks=[op.description if op else {} for op in actor.ops],
        episodes=table,
        trace=trace,
        timelines=audit,
    )
