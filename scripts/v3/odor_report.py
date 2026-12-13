"""Verify VO2 rollouts and build per-episode and per-window tables. No model inputs."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import GRAPH, SPEED, fingerprint, load_circuit
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_audit import REGISTRY, decode
from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.odor_timing import (
    CELLS,
    CHANNELS,
    CONTROLS,
    DEV,
    EPS,
    PAST,
    POST,
    START,
    STOP,
    N,
    anchors,
    classify,
    grid,
    odor_detected,
)

DELAYS = (1, 5, 10, 20, 40)
ARMS = ("intact", "central_low", "orn_low", "low", "sham")


def decompose(values):
    """Symmetric high minus low differences, averaging both settings of the other factor."""
    a, b, c, d, _ = np.moveaxis(np.asarray(values, np.float64), -2, 0)
    core = ((a - b) + (c - d)) / 2
    receptor = ((a - c) + (b - d)) / 2
    np.testing.assert_allclose(core + receptor, a - d, atol=1e-12, rtol=0)
    return a - d, core, receptor


def reversal(start, end, minimum):
    if min(abs(start), abs(end)) <= minimum:
        return "small"
    return "reverse" if start * end < 0 else "same"


def feedback_controls(arrays):
    """A matched edge set is reported only for a seed actually replayed."""
    return [s for s in CONTROLS if f"matched_feedback/EPG/{s}" in arrays]


def success_controls(windows):
    """Count uses of each actual control episode, including its first pairing."""
    uses = Counter(
        (w["seed"], w["world"], w["motion"], w["scenario"], w["episode"])
        for w in windows
        if w["kind"] == "success_at_end"
    )
    return dict(
        windows=sum(uses.values()),
        unique_episodes=len(uses),
        max_uses=max(uses.values(), default=0),
    )


def check_reports(path, seed, cell, revision):
    m = read(path / "manifest.json")
    rows = m["rows"]
    ids, labels = grid(seed, cell)
    if (
        m["study"] != "odor-timing"
        or m.get("world_version") != WORLD_VERSION
        or m["revision"] != revision
        or m["smoke"]
        or (seed, cell) != (m["seed"], m["cell"])
        or m["protocol"] != file_sha256(DEV)
        or m["graph"] != GRAPH
        or m["parent"] != read(REGISTRY)["VO2"][str(seed)]
        or tuple(m["channels"]) != ARMS
        or ARMS != CHANNELS
        or CELLS[cell] != (m["world"], m["motion"])
        or [r["episode_seed"] for r in rows] != ids
        or [r["scenario"] for r in rows] != labels
        or max(m["errors"].values()) > EPS
        or m["position_max"] > 0.01
        or m["prefix_max"] > EPS
    ):
        raise ValueError("unexpected run identity, grid or prefix")

    def data(name):
        f = path / (name + ".npz")
        if file_sha256(f) != m[name]:
            raise ValueError("changed " + name)
        with np.load(f, allow_pickle=False) as z:
            return {k: z[k] for k in z if k not in ("code", "start", "k")}

    traj, replay = data("trajectory"), data("replay")
    loop = m["cuts"]["feedback/EPG"]["loop"]
    controls = feedback_controls(replay)
    physical = {
        frozenset(m["cuts"][f"matched_feedback/EPG/{s}"]["slots"])
        for s in controls
        if f"matched_feedback/EPG/{s}" in m["cuts"]
    }
    if (
        controls != feedback_controls(m["cuts"])
        or controls != loop.get("selected_seeds")
        or len(physical) != len(controls)
        or len(controls) != loop.get("distinct_controls")
        or list(CONTROLS[len(controls) :]) != loop.get("missing_seeds")
    ):
        raise ValueError("feedback controls disagree with the recorded cuts")
    if m["windows"] != anchors(rows, traj):
        raise ValueError("unregistered control or window")
    for i, r in enumerate(rows):
        live = traj["live"][i]
        if (
            not np.array_equal(live, np.arange(len(live)) < r["steps"])
            or (r["outcome"], r["event_step"]) != classify(r, traj["after_d"][i])
            or r["variant"] != "VO2"
            or r["train_seed"] != seed
            or r["commit"] != revision
            or r["world"] != m["world"]
            or r["motion"] != m["motion"]
        ):
            raise ValueError("row mismatch")
    return m, traj, replay


def telemetry(data):
    speed, turn = np.moveaxis(data["command"], -1, 0)
    applied, rotation = np.moveaxis(data["applied"], -1, 0)
    angle = data["bearing"]
    return dict(
        d=data["d"],
        closing=data["closing"],
        outward=data["outward"],
        bearing=np.degrees(abs(angle)),
        odor=data["odor"].mean(-1),
        missing=~odor_detected(data["odor"]) & (data["valid"][:, :, 2] > 0),
        speed=speed,
        sent=applied,
        turn=abs(turn),
        executed_turn=abs(rotation),
        limited=abs(speed - applied) > 1e-6,
        aligned=abs(angle) <= np.pi / 4,
        forward=applied * np.cos(angle),
        gap=applied * np.cos(angle) - data["outward"],
    )


def summaries(metrics, index, start, end):
    return {
        key: float(values[index, start:end].mean(dtype=float)) for key, values in metrics.items()
    }


def window_record(entry, idx, data, replay):
    row, t = entry["row"], entry["t"]
    nt = int(data["live"][row, t : t + POST].sum())
    if not 1 <= nt <= POST:
        raise ValueError("no live follow-up")
    pre = replay["active"][idx]
    velocity = replay["motion"][idx]
    applied = replay["limited"][idx]
    np.testing.assert_allclose(pre[:, 0], data["command"][row, t - PAST : t], rtol=0, atol=EPS)
    for values, key in ((velocity, "command"), (applied, "applied")):
        np.testing.assert_allclose(values[:nt, 0], data[key][row, t : t + nt], rtol=0, atol=EPS)
        np.testing.assert_allclose(values[:nt, 4], values[:nt, 0], rtol=0, atol=EPS)
        if values[nt:].any():
            raise ValueError("unmasked observations after reset")
    np.testing.assert_allclose(
        replay["restore"][idx], velocity[:, 0] - velocity[:, 1], rtol=0, atol=2 * EPS
    )
    base = pre[-1, 0].astype(float) - pre[-1, 1].astype(float)
    result = dict(n=nt, prior_v=base[0], prior_w=base[1])
    for name, values in (("cmd", velocity), ("limit", applied)):
        complete, central, orn = decompose(values)
        for j in DELAYS:
            if j <= nt:
                for arm, diff in (("total", complete), ("core", central), ("orn", orn)):
                    for a, axis in enumerate(("v", "w")):
                        result[f"{name}_{arm}_{axis}{j}"] = float(diff[j - 1, a])
        if name == "cmd":
            result["status"] = (
                reversal(base[0], complete[-1, 0], 1e-5) if nt == POST else "censored"
            )
            result["strict"] = (
                reversal(base[0], complete[-1, 0], 0.001) if nt == POST else "censored"
            )
            result["opposed"] = bool(
                result["status"] == "reverse"
                and base[0] * central[-1, 0] > 0
                and central[-1, 0] * orn[-1, 0] < 0
                and abs(orn[-1, 0]) > abs(central[-1, 0])
            )
    controls = feedback_controls(replay)
    for j in DELAYS:
        if j > nt:
            continue
        reference = replay["restore"][idx, j - 1].astype(float)
        delta = replay["feedback/EPG"][idx, j - 1].astype(float) - reference
        for a, axis in enumerate(("v", "w")):
            result[f"carry_{axis}{j}"] = float(reference[a])
            result[f"passive_{axis}{j}"] = float(replay["passive"][idx, j - 1, a])
            result[f"cut_{axis}{j}"] = float(delta[a])
            for s in controls:
                value = replay[f"matched_feedback/EPG/{s}"][idx, j - 1, a]
                result[f"matched_{s}_{axis}{j}"] = float(value - reference[a])
    return result


def approach(speed, cosine, outward):
    """Separate contributions from speed, heading, and target motion to closing rate."""
    first, last = slice(0, 20), slice(40, 60)
    v, c, o = (np.asarray(x, dtype=np.float64) for x in (speed, cosine, outward))
    parts = dict(
        v_part=(v[last] - v[first]) * (c[last] + c[first]) / 2,
        heading_part=(c[last] - c[first]) * (v[last] + v[first]) / 2,
        target_part=o[first] - o[last],
    )
    total = v * c - o
    np.testing.assert_allclose(sum(parts.values()), total[last] - total[first], atol=1e-12, rtol=0)
    return {k: float(x.mean()) for k, x in parts.items()}


def motor_change(terms, bias):
    def speed(x, y):
        return 0.5 / (1 + np.exp(-(x + y + bias)))

    p0, b0 = terms[:20].T
    p1, b1 = terms[40:60].T
    a, b, c, d = speed(p1, b1), speed(p0, b1), speed(p1, b0), speed(p0, b0)
    return {
        "p09_change": float(np.mean((a - b + c - d) / 2)),
        "b05_change": float(np.mean((a - c + b - d) / 2)),
    }


def readout(p, traj):
    rates = torch.tensor(traj["x"], dtype=torch.float64)
    predicted = decode(p, rates.flatten(0, 1)).reshape(*rates.shape[:2], 2).numpy()
    live = traj["live"]
    err = float(abs(predicted[live] - traj["command"][live]).max())
    if not err <= EPS or tuple(p.readout.speed_types) != SPEED:
        raise ValueError("unexpected DN readout")
    d = p.readout
    z = (rates - d.rate_mean.double()) / d.rate_scale.double()
    terms = (z @ d.speed_means.double()) * d.speed_weight.double()
    return terms.numpy(), d.speed_bias.item(), err


def tables(path, seed, cell, revision, p):
    m, traj, replay = check_reports(path, seed, cell, revision)
    if fingerprint(p.state_dict()) != m["weights"]:
        raise ValueError("weight mismatch")
    terms, bias, m["errors"]["dn_all"] = readout(p, traj)
    metrics = telemetry(traj)
    episodes, windows = [], []
    for i, r in enumerate(m["rows"]):
        key = dict(
            world=r["world"],
            motion=r["motion"],
            seed=seed,
            episode=r["episode_seed"],
            scenario=r["scenario"],
            outcome=r["outcome"],
        )
        n = min(STOP, r["steps"])
        mean = summaries(metrics, i, START, n) if n > START else {}
        episodes.append(
            {
                **key,
                "steps": r["steps"],
                "event_step": r["event_step"],
                "tracking": r["tracking_fraction"],
                "end_s": r["end_s"],
                "observed_steps": max(0, n - START),
                **mean,
            }
        )
    for j, entry in enumerate(m["windows"]):
        r = m["rows"][entry["row"]]
        src = m["rows"][entry["source"]]
        row, t = entry["row"], entry["t"]
        values = window_record(entry, j, traj, replay)
        record = dict(
            world=r["world"],
            motion=r["motion"],
            seed=seed,
            episode=r["episode_seed"],
            scenario=r["scenario"],
            outcome=r["outcome"],
            kind=entry["kind"],
            t=t,
            source_episode=src["episode_seed"],
            source_outcome=src["outcome"],
            source_scenario=src["scenario"],
            **values,
        )
        for k, a, b in [
            ("lead", t - PAST, t),
            ("middle", t, min(t + 20, r["steps"])),
            ("last", t + 20, min(t + 40, r["steps"])),
        ]:
            if b > a:
                record.update(
                    {k + "_" + field: v for field, v in summaries(metrics, row, a, b).items()}
                )
        if values["n"] == POST:
            section = slice(t - PAST, t + POST)
            record.update(
                approach(
                    metrics["sent"][row, section],
                    np.cos(traj["bearing"][row, section].astype(float)),
                    metrics["outward"][row, section],
                )
            )
            record.update(motor_change(terms[row, section], bias))
            if (
                abs(
                    record["p09_change"]
                    + record["b05_change"]
                    - (record["last_speed"] - record["lead_speed"])
                )
                > 2 * EPS
            ):
                raise ValueError("invalid decomposition")
        windows.append(record)
    return (
        episodes,
        windows,
        {k: m[k] for k in ("prefix_max", "position_max", "onset_pairs", "seconds", "errors")},
    )


def write_table(path, rows):
    import io

    f = io.StringIO()
    writer = csv.DictWriter(
        f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return write_file(path, lambda stream: stream.write(f.getvalue().encode()))


@torch.no_grad()
def report(root, out, models):
    revision = (root / "commit").read_text().strip()
    episodes, windows, checks = [], [], {}
    for seed in range(1, 6):
        p = load_circuit(models, REGISTRY, "VO2", seed).policy
        for c in range(len(CELLS)):
            folder = root / "cohort" / f"seed{seed}-{c}"
            ep, win, stats = tables(folder, seed, c, revision, p)
            if len(ep) != 2 * N:
                raise ValueError("incomplete cell")
            checks[folder.name] = {
                **stats,
                "manifest": file_sha256(folder / "manifest.json"),
                "success_controls": success_controls(win),
            }
            episodes.extend(ep)
            windows.extend(win)
    if len({(r["episode"], r["scenario"]) for r in episodes}) != len(episodes):
        raise ValueError("unexpected duplicated episode IDs")
    meta = dict(
        revision=revision,
        world_version=WORLD_VERSION,
        grid=checks,
        episodes=len(episodes),
        windows=len(windows),
        success_controls=success_controls(windows),
        episode_sha256=write_table(out / "episodes.csv", episodes),
        window_sha256=write_table(out / "windows.csv", windows),
    )
    print(len(episodes), len(windows), write_new(out / "verified.json", meta))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--models", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    with ScipyInference():
        report(args.root, args.out, args.models)
