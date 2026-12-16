"""Independent CPU checks on the policy's own trajectories, not a performance gate."""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import (
    FROZEN_VERSION,
    WORLD_VERSION,
    changes,
    fingerprint,
    frozen_fingerprint,
)

from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_world import episode_numbers, settings
from scripts.v3.odor_timing import START, STOP
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import CANDIDATES, load_a3
from scripts.v3.temporal_events import describe, summarize
from scripts.v3.temporal_probe import (
    SEED,
    aggregate,
    assess,
    feature_sets,
    sample,
    target,
)
from scripts.v3.temporal_probe import (
    inputs as d3_inputs,
)
from scripts.v3.temporal_rollout import OFFSETS, WORLDS, N, check_records


def native_commands(p, raw):
    """The frozen readout stacks on dimension 1, so give it a 2-D batch."""
    require(raw.ndim == 3 and raw.shape[2] == 10, "expected time by episode by DN")
    distribution = p._distribution(p.readout(raw.flatten(0, 1)))
    return distribution.mode().unflatten(0, raw.shape[:2])


def load_packet(root, world, split, motion, p):
    folder = root / world / split
    m = read(folder / "manifest.json")
    note = read(folder / (motion + ".json"))
    fname = folder / (motion + ".npz")
    seeds = episode_numbers(settings()[0], split, 1, OFFSETS[split][motion], N)
    require(
        note == m["windows"][motion]
        and note["digest"] == file_sha256(fname)
        and note["seeds"] == seeds
        and note["offset"] == OFFSETS[split][motion]
        and m["seed"] == 1
        and m["n"] == N
        and m["device"] == "cpu"
        and m["world_version"] == WORLD_VERSION
        and m["frozen_version"] == FROZEN_VERSION
        and m["world"] == world
        and m["split"] == split
        and m["frozen"] == frozen_fingerprint(p)
        and m["dynamics"] == fingerprint(changes(p))
        and m["types"]
        == p.graph.type_names[p.graph.type_index[p.readout.node_indices.numpy()]].tolist(),
        "inconsistent A-3 replication",
    )
    with np.load(fname, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files if k != "code"}
    require(
        data["seed"].tolist() == seeds and data["wander"].tolist() == [motion == "wander"] * N,
        "unexpected motion or episode substitution",
    )
    check_records({k: torch.from_numpy(v) for k, v in data.items()}, ["occlusion"] * N)
    raw = torch.from_numpy(data["dn"])
    y = native_commands(p, raw).numpy()
    require(np.max(np.abs((y - data["action"])[data["live"]])) <= 2e-5, "different readout")
    return data, note, m["types"]


def outcomes(data):
    events = {}
    for j, seed in enumerate(data["seed"]):
        lost = int((~data["near"][:, j]).sum())
        contact = int(data["contact"][:, j].max())
        if contact:
            outcome = ("none", "target", "wall", "both")[contact]
        elif data["terminal_success"][:, j].any():
            outcome = "success"
        else:
            outcome = "too_far" if lost > 240 else "other_miss"
        x = {k: data[k][START:STOP, j] for k in ("live", "applied")}
        x.update(
            d=data["kinematics"][START:STOP, j, 0],
            bearing=data["kinematics"][START:STOP, j, 1],
            closing=data["kinematics"][START:STOP, j, 2],
            command=data["action"][START:STOP, j],
            odor=data["raw_odor"][START:STOP, j],
            valid=data["sensor"][START:STOP, j, -4:],
        )
        events[str(seed)] = describe(x, data["tracked"][:, j], outcome)
    return events


def sensor_checks(item):
    """Time-dependent observational controls. Never read the targets to construct a cue."""
    h = item["sensor"]
    detected = h[:, -20:, 6] > 0.5
    any_recent = detected.any(1)
    seen = detected[:, -1]
    last = 19 - np.argmax(detected[:, ::-1], axis=1)
    idx = np.arange(len(h))
    previous = h[idx, last + 20, 7]
    now = h[:, -1, 7]
    # Antenna angle 45 degrees. The sign of a change in upwind angle
    # reflects apparent heading drift, also affected by field meander.
    wind = h[:, -20:, 2:4]
    cross = wind[:, 0, 1] * wind[:, -1, 0] - wind[:, 0, 0] * wind[:, -1, 1]
    cues = dict(
        instant_odor=now,
        last_odor=np.where(any_recent, previous, 0),
        avg_odor=h[:, -20:, 7].mean(1),
        wind_change=cross,
        native_turn=item["action"][:, 1],
    )
    return cues, dict(detected=seen, recent_loss=~seen & any_recent, absent=~any_recent)


def strata(item):
    cues, masks = sensor_checks(item)
    keep, y = target(item, "side")
    rows = {}
    for name, which in masks.items():
        take = which & keep
        n = int(take.sum())
        sign = y[take]
        ids = item["ep"][take]
        counts = [int(len(np.unique(ids[sign == s]))) for s in (-1, 1)]
        result = rows[name] = dict(n=n, episodes=int(len(np.unique(ids))), sides=counts)
        if not min(counts):
            continue
        z = np.column_stack([v[take] for v in cues.values()])
        per, present = aggregate(0.5 + 0.5 * np.sign(z * sign[:, None]), sign, ids)
        means = (per.sum(0) / present.sum(0)[:, None]).mean(0)
        result["accuracy"] = dict(zip(cues, means.tolist(), strict=True))
    require(sum(x["n"] for x in rows.values()) == keep.sum(), "nonexclusive history categories")
    return rows


def diagnosis(p, a, b):
    require(len(set(a["ep"]) & set(b["ep"])) == 0, "episode overlap")
    train = feature_sets(a, SEED)
    test = feature_sets(b, SEED + 1)
    for rows, features in ((a, train), (b, test)):
        r = p.readout
        y = r.normalize_rates(torch.from_numpy(rows["dn"]).float())
        features["bilateral_steer"] = (y @ r.steer_means).numpy().astype(float)
        features["current_plus_dn"] = np.column_stack((features["now"], features["dn"]))
    tasks = {
        k: assess(a, b, train, test, k) for k in ("gap", "outward", "side", "moderate", "early")
    }
    return dict(tasks=tasks, cues=strata(b))


def combine(parts):
    entries = [*parts.values()]
    return {k: np.concatenate([v[k] for v in entries], 0) for k in entries[0]}


@torch.no_grad()
def run(wave, source, replay, world, out):
    torch.set_num_threads(1)
    p = load_a3(wave)
    out.mkdir(exist_ok=False, parents=True)
    stats = {}
    entries = {}
    notes = {}
    for split in OFFSETS:
        samples = {5: {}, 40: {}}
        group = {}
        for motion in OFFSETS[split]:
            data, note, types = load_packet(source, world, split, motion, p)
            notes[split + "_" + motion] = note["digest"]
            rows = outcomes(data)
            require(not group.keys() & rows.keys(), "repeated scene")
            group.update(rows)
            cut = {
                k: v if k in (*CANDIDATES, "seed", "wander") else v[START:STOP]
                for k, v in data.items()
            }
            for stride in samples:
                samples[stride][motion] = sample(cut, stride, types)
        require(len(group) == 2 * N, "incomplete split")
        stats[split] = summarize(list(group.values()))
        write_new(out / (split + "-events.json"), group)
        entries[split] = samples
    combined = {}
    for stride in (5, 40):
        a = combine(entries["collect"][stride])
        b = combine(entries["mechanism"][stride])
        result = diagnosis(p, a, b)
        if stride == 5:
            result["by_motion"] = {
                m: diagnosis(p, a, rows) for m, rows in entries["mechanism"][stride].items()
            }
            prior, _ = d3_inputs(replay, world, stride)
            result["from_d3"] = diagnosis(p, prior, b)
        combined[str(stride)] = result
        for task in ("side", "gap", "outward"):
            v = result["tasks"][task]
            print(
                world,
                stride,
                task,
                v["episodes"],
                v["qualified"],
                v.get("differences", {}).get("ordered40-bag40"),
                flush=True,
            )
    write_new(
        out / "summary.json", dict(world=world, packets=notes, stats=stats, diagnosis=combined)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wave", "source", "replay"):
        parser.add_argument(name, type=Path)
    parser.add_argument("world", choices=WORLDS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.wave, args.source, args.replay, args.world, args.out)
