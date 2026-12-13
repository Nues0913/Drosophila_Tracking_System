"""Recompute the registered GRU2 study from immutable paired episodes and samples.

The read-only probes run here, outside simulation. Neither coefficients nor decoded
labels are saved as policy inputs. The bootstrap unit is the training seed.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_io import read, write_new
from scripts.v3.gru_mechanism import ARMS, DEV, OFFSETS, ONSET, RELEASE, SAMPLE, N, grid

CONDITIONS = ("occlusion", "normal")
TARGETS = ("distance", "bearing_sine", "closing", "outward")
INPUTS = {"code": 298, "one": 35, "gru": 35, "dn": 10}
SEEDS = tuple(range(1, 6))
MOTIONS = tuple(OFFSETS)
BOOT = np.array(list(itertools.product(range(5), repeat=5)))
ACTIONS = ("gru_action", "fly_action", "one_action", "command", "applied")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_row(row):
    hit = row["contact"] != "none"
    steps = row["steps"]
    require(
        row["contact"] in {"none", "target", "wall", "both"} and hit == row["collision"],
        "invalid contact",
    )
    require(0 < steps <= 1200 and (hit or steps == 1200), "invalid termination")
    require(
        row["success"] == (not hit and round(1200 * row["tracking_fraction"]) >= 960),
        "inconsistent success",
    )
    require(
        row["too_far"]
        == (not hit and not row["success"] and round(1200 * row["within_distance_fraction"]) < 960),
        "inconsistent distance failure",
    )
    live = max(0, min(steps, RELEASE) - ONSET)
    require(
        row["window_live_steps"] == live and row["live_at_onset"] == (live > 0), "invalid exposure"
    )
    require(
        0 <= row["intervention_tracked"] <= live
        and row["intervention_fraction"] == row["intervention_tracked"] / 600,
        "invalid fixed denominator",
    )
    require(
        (not live and row["onset_separation_m"] is None)
        or (live and 0 <= row["onset_separation_m"] <= 0.01),
        "unmatched treatment onset",
    )


def load_cell(path, model, seed, motion, revision):
    """Refuse partial, mismatched, pilot or reused cells."""
    expected, labels = grid(seed, motion)
    arms = ARMS[model]
    m = read(path / "manifest.json")
    registry = read(REGISTRY)
    wanted = dict(
        study="gru-mechanism",
        smoke=False,
        revision=revision,
        train_seed=seed,
        motion=motion,
        source=model,
        protocol=file_sha256(DEV),
        episode_seeds=expected,
        window=[ONSET, RELEASE],
        scenarios=labels,
        arms=list(arms),
        pre_window_identical=True,
        sham_identical=True,
        parents={k: registry[k][str(seed)] for k in ARMS},
    )
    for key, value in wanted.items():
        require(m[key] == value, f"invalid {path.name} {key}")
    require(
        0 <= m["onset_max_distance_m"] <= 0.01 and 0 <= m["native_max_error"] <= 1e-4,
        "failed pairing or observer check",
    )
    for k, name in [("episodes", "episodes.jsonl"), ("measurements", "measurements.npz")]:
        require(file_sha256(path / name) == m[k], f"digest mismatch for {name}")
    records = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
    require(len(records) == len(arms) * len(expected), "incomplete grid")
    blocks = {}
    for i, arm in enumerate(arms):
        block = records[i * len(expected) : (i + 1) * len(expected)]
        for row, ep, case in zip(block, expected, labels, strict=True):
            require(
                (
                    row["train_seed"],
                    row["episode_seed"],
                    row["variant"],
                    row["world"],
                    row["motion"],
                    row["scenario"],
                    row["intervention"],
                    row["run_id"],
                    row["commit"],
                    row["artifact_sha256"],
                )
                == (
                    seed,
                    ep,
                    model,
                    "wind",
                    motion,
                    case,
                    arm,
                    "gru-mechanism",
                    revision,
                    m["parents"][model],
                ),
                "wrong paired episode",
            )
            validate_row(row)
        blocks[arm] = block
    for arm, group in blocks.items():
        for row, control in zip(group, blocks["intact"], strict=True):
            require(row["live_at_onset"] == control["live_at_onset"], "pre-onset dropout")
            if arm == "sham":
                require({**row, "intervention": "intact"} == control, "sham mismatch")
    with np.load(path / "measurements.npz", allow_pickle=False) as f:
        samples = dict(f)
    live = samples["live"]
    lengths = np.array([row["steps"] for row in blocks["intact"]])
    time = np.arange(ONSET, RELEASE, SAMPLE)
    require(
        live.dtype == np.bool_ and np.array_equal(live, time[None, :] < lengths[:, None]),
        "invalid sample coverage",
    )
    shapes = {**INPUTS, **dict.fromkeys(ACTIONS, 2)}
    for k, width in {**shapes, **dict.fromkeys(("d", "bearing", "closing", "outward"), 0)}.items():
        x = samples[k]
        require(
            x.shape == live.shape + ((width,) if width else ())
            and np.isfinite(x).all()
            and not x[~live].any(),
            f"bad samples {k}",
        )
    native = samples["gru_action" if model == "GRU2" else "fly_action"]
    require(
        float(np.abs(native[live] - samples["command"][live]).max()) == m["native_max_error"],
        "observer drift",
    )
    return blocks, samples, m


def quantify(values):
    x = np.asarray(values, dtype=float)
    require(x.shape == (5,) and np.isfinite(x).all(), "expected one value per seed")
    lo, hi = np.quantile(x[BOOT].mean(1), [0.025, 0.975])
    return dict(mean=float(x.mean()), low=float(lo), high=float(hi), seeds=x.tolist())


def counts(rows):
    hits = Counter(r["contact"] for r in rows)
    wins = sum(r["success"] for r in rows)
    far = sum(r["too_far"] for r in rows)
    return dict(
        n=len(rows),
        success=wins,
        collision=len(rows) - hits["none"],
        target=hits["target"],
        wall=hits["wall"],
        both=hits["both"],
        too_far=far,
        other=hits["none"] - wins - far,
        exposed=sum(r["live_at_onset"] for r in rows),
        tracked=sum(r["intervention_tracked"] for r in rows) / (600 * len(rows)),
    )


def paired(rows, control):
    def key(r):
        return (r["train_seed"], r["episode_seed"], r["motion"], r["scenario"], r["variant"])

    require(
        [key(r) for r in rows] == [key(r) for r in control]
        and len(set(map(key, rows))) == len(rows),
        "duplicate or mismatched pair",
    )
    base = [r["success"] for r in control]
    now = [r["success"] for r in rows]
    stats = counts(rows)
    stats["gained"] = sum(y and not x for x, y in zip(base, now, strict=True))
    stats["lost"] = sum(x and not y for x, y in zip(base, now, strict=True))
    effects = {}
    groups = []
    for seed in SEEDS:
        a = [r for r in rows if r["train_seed"] == seed]
        b = [r for r in control if r["train_seed"] == seed]
        require(len(a) == len(rows) // 5 and len(a) > 0, "unbalanced seed blocks")
        groups.append(counts(a))
        for k in ("success", "collision", "intervention_fraction"):
            diff = sum(x[k] - y[k] for x, y in zip(a, b, strict=True))
            effects.setdefault(k, []).append(100 * diff / len(a))
    stats["by_seed"] = groups
    stats["paired_pp"] = {k: quantify(x) for k, x in effects.items()}
    return stats


def split(n):
    """Even runs for fitting, odd for testing, cyclic control within each motion."""
    require(n >= 4 and n % 2 == 0, "use at least two pairs per motion")
    train = np.arange(2 * n).reshape(2, n)[:, ::2]
    return train.flatten(), (train + 1).flatten(), np.roll(train, 1, axis=1).flatten()


def ridge(x, y, query):
    """Fixed mean-square penalty, training statistics only, no serialized estimator."""
    require(len(x) > 0 and len(x) == len(y), "empty or inconsistent probe data")
    x, y, query = [np.asarray(a, dtype=np.float64) for a in (x, y, query)]
    center = x.mean(0)
    scale = x.std(0).clip(1e-6)
    design = (x - center) / scale
    bias = y.mean(0)
    cov = design.T @ design
    cov.flat[:: len(cov) + 1] += 0.01 * len(x)
    weights = np.linalg.solve(cov, design.T @ (y - bias))
    return ((query - center) / scale) @ weights + bias


def decode(samples, n=N):
    train, test, shuffle = split(n)
    y = np.stack(
        (samples["d"], np.sin(samples["bearing"]), samples["closing"], samples["outward"]), -1
    )
    live = samples["live"]
    require(len(live) == 2 * n, "motions must have equal episode counts")
    # Fix the feature rows and their normalization before changing label pairs.
    use = live[train] & live[shuffle]
    mask = live[test]
    actual = y[test][mask].astype(np.float64)
    denom = ((actual - actual.mean(0)) ** 2).sum(0)
    require(len(actual) > 1 and (denom > 0).all(), "no test variance")
    scores = {}
    for name in INPUTS:
        x = samples[name]
        design, query = x[train][use], x[test][mask]
        for label, indices in (("matched", train), ("shuffled", shuffle)):
            pred = ridge(design, y[indices][use], query)
            r2 = 1 - ((pred - actual) ** 2).sum(0) / denom
            scores[name + "_" + label] = dict(zip(TARGETS, r2.tolist(), strict=True))
    return dict(
        held_steps=int(mask.sum()),
        fit_steps=int(use.sum()),
        control_steps=int(use.sum()),
        scores=scores,
    )


def action_summary(s):
    """Paired descriptive outputs on the same codes. Geometry is evaluator-only."""
    d, b, c = s["d"], s["bearing"], s["closing"]
    ok = s["live"] & (np.abs(b) < np.pi / 4)
    result = {}
    for label, subset in (
        ("near", d <= 0.65),
        ("follow", (d > 0.65) & (d <= 1.2)),
        ("far", d > 1.2),
    ):
        for name, direction in (("all", True), ("closing", c > 0.05), ("opening", c < -0.05)):
            keep = ok & subset & direction
            group = dict(steps=int(keep.sum()), episodes=int(keep.any(1).sum()))
            if keep.any():
                for key in ("gru_action", "fly_action", "one_action"):
                    act = s[key][keep].astype(np.float64)
                    group[key] = dict(
                        speed=float(act[:, 0].mean()), turn_abs=float(np.abs(act[:, 1]).mean())
                    )
            result[label + "_" + name] = group
    return result


def window_slopes(samples):
    """Post hoc: do not confuse whole-episode slopes with slopes *inside* the window."""
    columns = ("gru_action", "one_action", "fly_action")
    command = np.stack([samples[k][:, :, 0] for k in columns], axis=-1).astype(np.float64)
    ok = samples["live"] & (np.abs(samples["bearing"]) < np.pi / 4)
    distance = samples["d"].astype(np.float64)
    den = 0.0
    cov = np.zeros(len(columns))
    n = 0
    for d, u, keep in zip(distance, command, ok, strict=True):
        if keep.sum() < 2:
            continue
        centered = d[keep] - d[keep].mean()
        den += centered @ centered
        cov += centered @ (u[keep] - u[keep].mean(axis=0))
        n += len(centered)
    return dict(
        steps=n,
        sxx=float(den),
        slopes={
            k: float(v / den) if den > 1e-12 else None for k, v in zip(columns, cov, strict=True)
        },
    )


def history_shift(samples):
    """Post-hoc split of native minus rest-initialized output into offset and variation."""
    live = samples["live"]
    require(live.any(), "no observations")
    delta = samples["gru_action"][live].astype(np.float64) - samples["one_action"][live]
    result = {"steps": int(live.sum())}
    for name, x in zip(("speed", "turn"), delta.T, strict=True):
        ms = float(x @ x / len(x))
        bias = float(x.mean())
        result[name] = dict(
            mean=bias, rms=ms**0.5, sd=float(x.std()), bias_fraction=bias**2 / ms if ms else None
        )
    return result


def make_report(root, revision):
    manifests = {}
    audit = []
    actions = {}
    shifts = {}
    slopes = {}
    probes = {}
    behavior = {}
    frozen = {}
    for model, arms in ARMS.items():
        all_rows = {k: [] for k in arms}
        for case in CONDITIONS:
            probes[model, case] = []
        for seed in SEEDS:
            columns = []
            for motion in MOTIONS:
                path = root / f"{model}-{seed}-{motion}"
                blocks, samples, m = load_cell(path, model, seed, motion, revision)
                require(
                    frozen.setdefault(seed, m["frozen_parameters"]) == m["frozen_parameters"],
                    "policy changed between runs",
                )
                manifests[path.name] = file_sha256(path / "manifest.json")
                audit.append(
                    {
                        k: m[k]
                        for k in (
                            "train_seed",
                            "motion",
                            "source",
                            "device",
                            "torch",
                            "seconds",
                            "onset_max_distance_m",
                            "native_max_error",
                            "exposed_per_group",
                        )
                    }
                )
                for k in arms:
                    all_rows[k] += blocks[k]
                columns.append(samples)
            for j, case in enumerate(CONDITIONS):
                section = slice(j * N, (j + 1) * N)
                both = {k: np.concatenate([x[k][section] for x in columns]) for k in columns[0]}
                probes[model, case].append(decode(both))
                actions[f"{model}/{case}/{seed}"] = action_summary(both)
                shifts[f"{model}/{case}/{seed}"] = history_shift(both)
                slopes[f"{model}/{case}/{seed}"] = window_slopes(both)
        for case in CONDITIONS:
            for motion in ("both", *MOTIONS):
                subsets = {
                    k: [
                        r
                        for r in all_rows[k]
                        if r["scenario"] == case and (motion == "both" or r["motion"] == motion)
                    ]
                    for k in arms
                }
                behavior[f"{model}/{case}/{motion}"] = {
                    k: paired(subsets[k], subsets["intact"]) for k in arms
                }
    decoded = {}
    for (model, case), parts in probes.items():
        summary = {
            name: {k: quantify([r["scores"][name][k] for r in parts]) for k in TARGETS}
            for name in parts[0]["scores"]
        }
        decoded[model + "/" + case] = dict(summary=summary, by_seed=parts)
    return dict(
        study="gru-mechanism",
        revision=revision,
        manifests=manifests,
        behavior=behavior,
        decoded=decoded,
        actions=actions,
        exploratory_history_shift=shifts,
        exploratory_window_slopes=slopes,
        audit=audit,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = make_report(args.root, args.revision)
    print("VERIFIED", len(report["audit"]), write_new(args.out, report))
    for key, arms in report["behavior"].items():
        if key.endswith("/both"):
            for k, v in arms.items():
                print(key, k, v["success"], v["collision"], v["too_far"], round(v["tracked"], 4))


if __name__ == "__main__":
    main()
