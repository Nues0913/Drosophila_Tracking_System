"""Outcome tables, paired event-time measures, and independent DN checks."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import GRAPH, SPEED, STEER, fingerprint, load_circuit
from flytrack_v3.cpu import ScipyInference

from scripts.v3.circuit_audit import REGISTRY, decode
from scripts.v3.circuit_io import read, write_new
from scripts.v3.cue_study import ARMS, CELLS, DELAYS, DEV, EPS, FOLLOW, START, STOP, N, events, grid
from scripts.v3.odor_report import readout, write_table
from scripts.v3.odor_timing import classify

FIELDS = ("world", "motion", "train_seed", "scenario", "episode_seed")
OUTCOMES = ("success", "target", "wall", "both", "too_far", "other")


def validate_rows(m, seed, cell, revision):
    ids, names = grid(seed, cell)
    rows = m["rows"]
    checks = m["checks"]
    if (
        m["smoke"]
        or m["study"] != "cue-study"
        or m["revision"] != revision
        or m["seed"] != seed
        or m["cell"] != cell
        or m["graph"] != GRAPH
        or m["protocol"] != file_sha256(DEV)
        or tuple(m["arms"]) != ARMS
        or len(rows) != len(ARMS) * len(ids)
        or m["parent"] != read(REGISTRY)["VO2"][str(seed)]
        or not checks["sham_identical"]
        or not checks["pre_window_identical"]
        or not max(checks["normal_prefix_max"], checks["decode"], *m["errors"].values()) <= EPS
        or not max(checks["normal_position_max"], checks["onset_max_distance_m"]) <= 0.01
    ):
        raise ValueError("invalid experiment or tolerance")
    for j, r in enumerate(rows):
        index = j % len(ids)
        if (
            r["intervention"] != ARMS[j // len(ids)]
            or r["episode_seed"] != ids[index]
            or r["scenario"] != names[index]
            or r["train_seed"] != seed
            or (r["world"], r["motion"]) != CELLS[cell]
            or r["commit"] != revision
            or r["variant"] != "VO2"
            or r["outcome"] not in OUTCOMES
            or (r["success"] != (r["outcome"] == "success"))
            or (r["collision"] != (r["outcome"] in ("target", "wall", "both")))
            or (r["success"] and (r["steps"] != 1200 or r["collision"]))
        ):
            raise ValueError("invalid episode alignment or outcome")
        if j >= len(ids) and (
            r["intervention"] == "sham"
            or (r["world"] == "v1compat" and r["intervention"] in ("wind_mean", "both_mean"))
        ):
            other = rows[index + (2 * len(ids) if r["intervention"] == "both_mean" else 0)]
            # Onset differences are recorded relative to intact, even for duplicated arms.
            if {**r, "intervention": other["intervention"]} != other:
                raise ValueError("sham or missing wind altered a result")


def verified(path, name, meta):
    f = path / (name + ".npz")
    if file_sha256(f) != meta[name]:
        raise ValueError("changed " + name)
    with np.load(f, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("non-finite record")
    return arrays


def summarize_arm(rows):
    """Summarize a single arm against paired control rows."""
    return dict(
        n=len(rows),
        **{name: sum(r["outcome"] == name for r in rows) for name in OUTCOMES},
        gained=sum(r["success"] and not r["baseline"] for r in rows),
        lost=sum(r["baseline"] and not r["success"] for r in rows),
        tracked=np.mean([r["intervention_fraction"] for r in rows]).item(),
    )


def identities(rows):
    baseline = {tuple(r[k] for k in FIELDS): r for r in rows if r["intervention"] == "intact"}
    combinations = {(tuple(r[k] for k in FIELDS), r["intervention"]) for r in rows}
    if combinations != {(key, arm) for key in baseline for arm in ARMS} or len(combinations) != len(
        rows
    ):
        raise ValueError("non-unique episode ID")
    return [{**r, "baseline": baseline[tuple(r[k] for k in FIELDS)]["success"]} for r in rows]


def comparisons(episodes):
    """Report the pooled cohort and the prespecified seed and motion strata."""
    grouped = defaultdict(list)
    for r in episodes:
        for seed, motion in (("all", "all"), (r["train_seed"], "all"), ("all", r["motion"])):
            grouped[r["world"], r["scenario"], seed, motion, r["intervention"]].append(r)
    rows = []
    for (world, scenario, seed, motion, arm), group in grouped.items():
        stats = summarize_arm(group)
        base = grouped[world, scenario, seed, motion, "intact"]
        if stats["gained"] - stats["lost"] != stats["success"] - sum(x["success"] for x in base):
            raise ValueError("unpaired outcome totals")
        rows.append(
            dict(world=world, scenario=scenario, seed=seed, motion=motion, arm=arm, **stats)
        )
    return rows


def direction(diff, bearing, valid, detect=True):
    if not valid:
        return "missing"
    if not detect:
        return "absent"
    if diff == 0 or bearing == 0:
        return "tie"
    return "same" if diff * bearing > 0 else "opposite"


def event_row(e, record, traj):
    i, t, n = e["row"], e["t"], e["n"]
    end = min(int(record["steps"]), STOP)

    def avg(name, start, stop):
        return float(traj[name][i, start:stop].mean(dtype=float))

    b = traj["bearing"][i, t]
    side = float(np.sign(b))
    left, right = traj["odor"][i, t].astype(float)
    wind = traj["wind"][i, t].astype(float)
    chem = traj["chemical"][i, t, :4].reshape(2, 2).astype(float)
    ok = traj["valid"][i, t] > 0.5
    item = {k: record[k] for k in FIELDS}
    item.update(
        kind=e["kind"],
        tick=t,
        n=n,
        steps_to_end=end - t,
        d=float(traj["d"][i, t]),
        closing=float(traj["closing"][i, t]),
        bearing=float(np.degrees(b)),
        speed=float(traj["command"][i, t, 0]),
        applied=float(traj["applied"][i, t, 0]),
        toward=float(traj["command"][i, t, 1]) * side,
        dose=(left + right) * 0.5,
        prior=avg("odor", t - 10, t),
        orn=float(chem.mean()),
        odor_side=direction(left - right, b, ok[2], max(left, right) > 0.001),
        wind_side=direction(wind[0] - wind[1], b, ok[3]),
        contrast=side * (left - right),
        wind_contrast=side * (wind[0] - wind[1]),
        left_right_orn=side * float(chem[0].mean() - chem[1].mean()),
    )
    item["dose_change"] = item["dose"] - item["prior"]
    for name, s in (("before", slice(t - 10, t)), ("after", slice(t, t + n))):
        item[name + "_angle"] = float(np.degrees(abs(traj["bearing"][i, s])).mean())
        item[name + "_toward"] = float(
            (np.sign(traj["bearing"][i, s]) * traj["applied"][i, s, 1]).mean()
        )
        item[name + "_v"] = float(traj["applied"][i, s, 0].mean())
    if e["kind"] == "deviation" and end - t >= 80:
        aligned = abs(traj["bearing"][i, t : t + 80]) <= np.pi / 4
        item["returned"] = int(np.lib.stride_tricks.sliding_window_view(aligned, 5).all(-1).any())
    return item


def effects(p, replay, points, traj):
    d = p.readout
    rates = torch.from_numpy(replay["rates"]).double()
    command = replay["command"]
    prediction = decode(p, rates.flatten(0, 2)).numpy().reshape(command.shape)
    mask = np.arange(FOLLOW) < np.asarray([r["n"] for r in points])[:, None]
    error = float(abs(prediction - command)[mask].max())
    if not error <= EPS or command[~mask].any() or replay["rates"][~mask].any():
        raise ValueError("invalid DN replay or timing")
    np.testing.assert_array_equal(command[:, :, 0], command[:, :, 1])
    np.testing.assert_array_equal(replay["rates"][:, :, 0], replay["rates"][:, :, 1])
    if tuple(d.speed_types) != SPEED or tuple(d.steer_types) != tuple(STEER):
        raise ValueError("unexpected DN projection")
    normalized = (rates - d.rate_mean.double()) / d.rate_scale.double()
    z = (normalized @ d.speed_means.double()) * d.speed_weight.double()
    y = (normalized @ d.steer_means.double()) * d.steer_weight.double()
    dv = (z[:, :, 0:1] - z).numpy()
    dw = (y[:, :, 0:1] - y).numpy()
    output = []
    for j, point in enumerate(points):
        i, t, n = point["row"], point["t"], point["n"]
        delta = command[j, :n, 0].astype(float) - traj["command"][i, t : t + n]
        error = max(error, float(abs(delta).max()))
        side = np.sign(traj["bearing"][i, t]).item()
        for delay in DELAYS:
            if delay > n:
                continue
            u = delay - 1
            for arm_index, arm in enumerate(ARMS):
                change = command[j, u, 0].astype(float) - command[j, u, arm_index].astype(float)
                output.append(
                    dict(
                        arm=arm,
                        delay=delay,
                        speed_effect=change[0],
                        toward_effect=side * change[1],
                        omega_effect=change[1],
                        **{"speed_" + s: dv[j, u, arm_index, a] for a, s in enumerate(SPEED)},
                        **{"turn_" + s: dw[j, u, arm_index, a] * side for a, s in enumerate(STEER)},
                        event=j,
                    )
                )
    if not error <= EPS:
        raise ValueError("native replay disagreement")
    return output, error


def geometry_pairs(traj, i):
    """At most one aligned pair of each kind, within the same first episode."""
    t = np.arange(START + 10, min(STOP, int(traj["live"][i].sum())), 10)
    d = traj["d"][i].astype(float)
    angle = np.abs(np.degrees(traj["bearing"][i].astype(float)))
    velocity = traj["closing"][i]
    valid = traj["valid"][i, :, 2] > 0.5
    t = t[(angle[t] <= 45) & valid[t[:, None] + np.arange(-10, 1)].all(1)]
    near = t[d[t] <= 0.65]
    far = t[(d[t] >= 1.2) & (d[t] <= 2)]
    if len(near) and len(far):
        yield "distance", int(near[0]), int(far[0])
    candidates = []
    for a in near[velocity[near] >= 0.03]:
        for b in near[velocity[near] <= -0.03]:
            gap, turn = abs(d[a] - d[b]), abs(angle[a] - angle[b])
            if abs(a - b) >= 20 and gap <= 0.1 and turn <= 15:
                candidates.append((gap, turn, int(a), int(b)))
    if candidates:
        _, _, a, b = min(candidates)
        yield "motion", a, b


def pair_samples(traj, records):
    rows = []
    for i, r in enumerate(records):
        for kind, a, b in geometry_pairs(traj, i):
            item = {k: r[k] for k in FIELDS}
            item["kind"] = kind
            for label, j in (("first", a), ("second", b)):
                dose = traj["odor"][i, j].mean(dtype=float)
                orn = traj["chemical"][i, j, :4].reshape(2, 2).mean(0, dtype=float)
                metrics = dict(
                    tick=j,
                    d=traj["d"][i, j],
                    angle=abs(np.degrees(traj["bearing"][i, j])),
                    closing=traj["closing"][i, j],
                    dose=dose,
                    change=dose - traj["odor"][i, j - 10 : j].mean(dtype=float),
                    full=orn[0],
                    partial=orn[1],
                    speed=traj["command"][i, j, 0],
                )
                item.update({label + "_" + k: v for k, v in metrics.items()})
            rows.append(item)
    return rows


def cell_data(folder, seed, cell, revision, p):
    m = read(folder / "manifest.json")
    validate_rows(m, seed, cell, revision)
    if fingerprint(p.state_dict()) != m["weights"]:
        raise ValueError("changed weights")
    traj = verified(folder, "trajectory", m)
    replay = verified(folder, "replay", m)
    points = events(traj)
    if m["events"] != points or len(points) != len(replay["command"]):
        raise ValueError("event selection changed")
    rows = m["rows"]
    for i, base in enumerate(rows[: 2 * N]):
        if not np.array_equal(
            traj["live"][i], np.arange(traj["live"].shape[1]) < base["steps"]
        ) or classify(base, traj["after_d"][i]) != (base["outcome"], base["event_step"]):
            raise ValueError("first-episode outcome changed")
    if CELLS[cell][0] == "v1compat":
        if traj["valid"][:, :, 3].any():
            raise ValueError("unexpected Puff wind")
        for key in ("rates", "command"):
            a = replay[key]
            np.testing.assert_array_equal(a[:, :, 0], a[:, :, 3])
            np.testing.assert_array_equal(a[:, :, 2], a[:, :, 4])
    _, _, err = readout(p, traj)
    measured = [event_row(e, rows[e["row"]], traj) for e in points]
    changes, error = effects(p, replay, points, traj)
    for row in changes:
        event = measured[row.pop("event")]
        row.update({k: event[k] for k in (*FIELDS, "kind", "tick")})
    stats = dict(
        seconds=m["seconds"],
        prefix=m["checks"],
        errors=m["errors"],
        dn=err,
        recheck=error,
        manifest=file_sha256(folder / "manifest.json"),
    )
    return identities(rows), measured, changes, stats, pair_samples(traj, rows[: 2 * N])


@torch.no_grad()
def report(root, models, out):
    revision = (root / "commit").read_text().strip()
    episodes, measures, samples, checks, pairs = [], [], [], {}, []
    for seed in range(1, 6):
        p = load_circuit(models, REGISTRY, "VO2", seed).policy
        for c in range(len(CELLS)):
            folder = root / "cohort" / f"seed{seed}-{c}"
            rows, items, effects, stats, matched = cell_data(folder, seed, c, revision, p)
            pairs.extend(matched)
            checks[folder.name] = stats
            episodes.extend(rows)
            measures.extend(items)
            samples.extend(effects)
    unique = {(r["episode_seed"], r["scenario"], r["intervention"]) for r in episodes}
    if len(unique) != len(episodes) or len(unique) != 2 * N * len(ARMS) * len(CELLS) * 5:
        raise ValueError("incomplete or duplicate cohort")
    result = dict(revision=revision, checks=checks)
    for name, table in (
        ("episodes", episodes),
        ("events", measures),
        ("effects", samples),
        ("geometry", pairs),
        ("comparisons", comparisons(episodes)),
    ):
        result[name] = dict(rows=len(table), sha256=write_table(out / f"{name}.csv", table))
        print(name, result[name], flush=True)
    print(write_new(out / "verified.json", result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ScipyInference():
        report(args.root, args.models, args.out)
