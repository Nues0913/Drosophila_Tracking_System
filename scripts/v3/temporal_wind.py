"""Separate earlier and recent directional wind effects at first deviation.

Offline only. Event times select *recorded observations*. Responses do not
change the world, feed an actor or define a policy for switching sensors.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint, observations

from scripts.v3.circuit_io import write_file, write_new
from scripts.v3.circuit_world import simulation
from scripts.v3.odor_timing import START, STOP
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import load_a3
from scripts.v3.temporal_events import is_case
from scripts.v3.temporal_memory import verify
from scripts.v3.temporal_probe import REPS, SEED, interval
from scripts.v3.temporal_rollout import OFFSETS, N, masked
from scripts.v3.temporal_transfer import load_packet, outcomes

LAG = 10
DURATION = 20
ARMS = ("original", "old", "recent", "both")
METRICS = ("correct", "angular", "speed")


def symmetric(x):
    """Keep the common antenna signal, validity flags and every other sense."""
    require(x.shape[-1] == 298 and x.is_floating_point(), "unknown encoding")
    z = x.clone()
    z[..., 292:294] = x[..., 292:294].mean(-1, keepdim=True)
    return z


def measure(response, bearing, valid):
    """[episode, time, arm, action + DN] to per-episode means."""
    require(
        response.shape == (*valid.shape, 4, 12)
        and bearing.shape == valid.shape
        and valid.any(1).all()
        and np.isfinite(response).all(),
        "invalid response or empty window",
    )
    ang = np.sign(bearing[..., None]) * response[..., 1]
    per_step = np.stack((ang > 0, ang, response[..., 0]), -1).astype(float)
    weight = valid / valid.sum(1, keepdims=True)
    return (per_step * weight[:, :, None, None]).sum(1)


def contrasts(x):
    require(x.shape[-1] == 4, "missing condition")
    a, h, r, both = np.moveaxis(x, -1, 0)
    return dict(
        both_minus_original=both - a,
        old_only=h - a,
        recent_only=r - a,
        old_main=(h - a + both - r) / 2,
        recent_main=(r - a + both - h) / 2,
    )


def stats(x, motion):
    n = len(x)
    if not n:
        return dict(n=n)
    rng = np.random.default_rng(SEED)
    plan = np.column_stack(
        [
            rng.choice(group, size=(REPS, len(group)))
            for group in (np.flatnonzero(motion == k) for k in np.unique(motion))
        ]
    )
    require(plan.shape == (REPS, n), "wrong bootstrap unit")
    result = dict(n=n)
    for i, name in enumerate(METRICS):
        z = x[:, :, i]
        row = result[name] = dict(zip(ARMS, z.mean(0).tolist(), strict=True))
        for key, d in contrasts(z).items():
            row[key] = dict(value=float(d.mean()), interval=interval(d[plan].mean(1)))
    return result


def warrants_closure(groups):
    if groups["all"]["n"] < 30 or groups["opportunity"]["n"] < 12:
        return False
    point = {k: v["correct"]["both_minus_original"] for k, v in groups.items() if v["n"]}
    return (
        point["all"]["value"] >= 0.05
        and point["all"]["interval"][0] > 0
        and point["opportunity"]["value"] >= 0.05
        and all(m in point and point[m]["value"] > 0 for m in ("curved", "wander"))
    )


def record_states(p, frames, lanes, cuts):
    """Store both states just before a common half-second of sensory inputs."""
    require(len(cuts) > 0 and min(cuts) > 0 and max(cuts) < len(frames), "invalid cut")
    state = p.initial_central_state(N * 2, "cpu")
    starts = torch.empty((len(lanes), 2, state.shape[-1]), dtype=state.dtype)
    for i, x in enumerate(frames[: max(cuts)]):
        pair = torch.cat((x, symmetric(x)), dim=0)
        state = p.forward_code(pair, state).central_state
        rows = np.flatnonzero(cuts == i + 1)
        if len(rows):
            starts[rows] = state.unflatten(0, (2, N))[:, lanes[rows]].transpose(0, 1)
    return starts


def replay(p, frames, state):
    collected = []
    for i, x in enumerate(frames):
        step = p.forward_code(x, state)
        state = step.central_state
        if i >= LAG:
            collected.append(torch.cat((step.dist.mode(), step.aux["dn_rates"]), 1))
    return torch.stack(collected, 1).numpy()


def rebuild(p, d, motion, stop):
    """Mechanism packets omit the 288 visual features. Re-render the exact recorded path."""
    require(0 < stop <= STOP and len(d["seed"]) == N, "invalid reference length")
    sim = simulation(p.contract, "wind", motion, ["occlusion"] * N, "cpu")
    require(not sim.fused, "CPU only")
    obs = sim.reset(None, torch.from_numpy(d["seed"]))
    state = p.initial_sensory_state(N, "cpu")
    live = torch.ones(N, dtype=torch.bool)
    frames = []
    for i in range(stop):
        code, state = p.sense(observations(obs, p.contract), state)
        frames.append(masked(code, live))
        require(
            np.array_equal(live.numpy(), d["live"][i])
            and np.array_equal(frames[-1][:, 288:].numpy(), d["sensor"][i])
            and np.array_equal(masked(obs["odor"], live).numpy(), d["raw_odor"][i]),
            f"sensory replay diverged at step {i}",
        )
        outcome = sim.step(torch.from_numpy(d["action"][i]))
        done = outcome.terminated | outcome.truncated
        applied = outcome.final_privileged["agent_velocity"]
        require(
            np.array_equal(masked(applied, live).numpy(), d["applied"][i])
            and np.array_equal((done & live).numpy(), d["end"][i]),
            f"physics replay diverged at step {i}",
        )
        obs = outcome.obs
        live = live & ~done
        if i in (0, 159, 399, stop - 1):
            print("replay", motion, i + 1, stop, flush=True)
    return torch.stack(frames)


def panel(p, source, motion):
    d, note, _ = load_packet(source, "wind", "mechanism", motion, p)
    events = outcomes(d)
    episodes = [events[str(s)] for s in d["seed"]]
    lanes = np.array(
        [i for i, e in enumerate(episodes) if e.get("confirmed_before") and e["first"]["response"]],
        dtype=int,
    )
    rows = [episodes[i] for i in lanes]
    require(len(lanes) == len(rows) > 0, "empty paired panel")
    confirm = START + np.array([r["first"]["confirm"] for r in rows])
    length = np.array([r["first"]["response"]["n"] for r in rows])
    require((length <= DURATION).all() and (confirm + length <= STOP).all(), "event overflow")
    frames = rebuild(p, d, motion, int(max(confirm + length)))
    frame_sha = hashlib.sha256(frames.numpy().tobytes()).hexdigest()
    cuts = confirm - LAG
    base = record_states(p, frames, lanes, cuts)
    times = confirm + np.arange(-LAG, DURATION)[:, None]
    x = frames[times.clip(max=len(frames) - 1), lanes]
    v = np.arange(DURATION) < length[:, None]
    t = times[LAG:].T
    require(d["live"][t, lanes[:, None]][v].all(), "inactive scoring step")
    ref = np.concatenate([d[k][t, lanes[:, None]] for k in ("action", "dn")], -1)
    responses = []
    for mask in range(4):
        z = symmetric(x) if mask & 2 else x
        responses.append(replay(p, z, base[:, mask & 1]))
    errors = dict(
        native=verify(responses[0][v], ref[v]), restored=verify(replay(p, x, base[:, 0])[v], ref[v])
    )
    output = np.stack(responses, 2)
    bearing = d["kinematics"][t, lanes[:, None], 1]
    values = measure(output, bearing, v)
    factual = np.array(
        [[r["first"]["response"][k] for k in ("correct", "command", "speed")] for r in rows]
    )
    errors["factual"] = verify(values[:, 0], factual)
    packet = dict(
        seed=d["seed"][lanes],
        motion=d["wander"][lanes],
        confirm=confirm,
        valid=v,
        bearing=np.where(v, bearing, 0),
        raw=np.where(v[..., None, None], output, 0),
        values=values,
        opportunity=np.array([is_case(r) for r in rows]),
        success=np.array([r["outcome"] == "success" for r in rows]),
    )
    print("verified", motion, len(rows), errors, flush=True)
    return packet, dict(source=note["digest"], frames=frame_sha, steps=len(frames), errors=errors)


@torch.no_grad()
def run(wave, source, out):
    torch.set_num_threads(1)
    require(not out.exists(), "output already exists")
    p = load_a3(wave)
    stamp = frozen_fingerprint(p), fingerprint(changes(p))
    p.refresh_rest_state(full=True)
    parts = []
    checks = {}
    for motion in OFFSETS["mechanism"]:
        packet, checks[motion] = panel(p, source, motion)
        parts.append(packet)
    data = {key: np.concatenate([d[key] for d in parts]) for key in parts[0]}
    require(
        len(set(data["seed"])) == len(data["seed"])
        and (frozen_fingerprint(p), fingerprint(changes(p))) == stamp,
        "episode overlap or circuit alteration",
    )
    m = data["motion"]
    groups = {
        name: stats(data["values"][use], m[use])
        for name, use in dict(
            all=np.ones_like(m),
            curved=~m,
            wander=m,
            opportunity=data["opportunity"],
            success=data["success"],
        ).items()
    }
    out.mkdir(parents=True, exist_ok=False)
    digest = write_file(out / "responses.npz", lambda f: np.savez_compressed(f, **data))
    write_new(
        out / "summary.json",
        dict(
            frozen=stamp[0],
            dynamics=stamp[1],
            checks=checks,
            records=digest,
            groups=groups,
            arms=ARMS,
            warrants_lesion=warrants_closure(groups),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wave", "source", "out"):
        parser.add_argument(name, type=Path)
    ns = parser.parse_args()
    run(ns.wave, ns.source, ns.out)
