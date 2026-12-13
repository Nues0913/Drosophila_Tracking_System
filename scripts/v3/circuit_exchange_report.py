"""Validate the full two-world factorial grid before computing paired contrasts.

The uncertainty interval uses the 32 matched development episode seeds as
clusters. It says nothing about variability over independently trained brains.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_compare import paired
from scripts.v3.circuit_exchange import ARMS, CAPACITY, compare
from scripts.v3.circuit_factor import CONDITIONS, EXTRAS
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings, summary


def design(meta):
    if "capacity" in meta:
        if meta["capacity"] != CAPACITY or not meta["coefficient_restored"]:
            raise ValueError("unregistered coefficient")
        return ARMS, 16000
    if meta["extra"] not in EXTRAS or not meta["parent_restored"]:
        raise ValueError("unregistered experimental group")
    return (*CONDITIONS, "control"), 17000


def check_profiles(arms, order):
    if set(arms) != set(order) or len({v["artifact"] for v in arms.values()}) != len(order):
        raise ValueError("missing or aliased conditions")
    a, b, c, d = [arms[k] for k in order[:4]]
    if (
        a["core"] != b["core"]
        or c["core"] != d["core"]
        or a["frozen"] != c["frozen"]
        or b["frozen"] != d["frozen"]
        or a["speed"] != c["speed"]
        or b["speed"] != d["speed"]
        or a["core"] == c["core"]
        or a["frozen"] == b["frozen"]
    ):
        raise ValueError("incomplete counterfactual")
    if "control" in arms:
        if arms["control"]["frozen"] != a["frozen"]:
            raise ValueError("changed control readout")
    elif a["speed"][0] != b["speed"][0] or a["speed"][1] == b["speed"][1]:
        raise ValueError("expect only the DNb05 coefficient to differ")


def unpack(archive):
    cfg, _ = settings()
    with zipfile.ZipFile(archive) as z:
        (member,) = [name for name in z.namelist() if name.endswith("/manifest.json")]
        meta = json.loads(z.read(member))
        raw = z.read(member.removesuffix("manifest.json") + "episodes.jsonl")
    order, offset = design(meta)
    check_profiles(meta["arms"], order)
    if (
        hashlib.sha256(raw).hexdigest() != meta["episodes"]
        or meta["split"] != "mechanism"
        or meta["protocol"] != file_sha256(DEV)
        or meta["seed"] != 1
        or meta["offset"] != offset
        or not meta["intervention_only"]
        or meta["n"] != 32
        or meta["target_pose_error"] > 1e-9
        or meta["aligned_pairs"] < 1
        or any(meta["start_error"].values())
        or any(meta["observation_error"].values())
    ):
        raise ValueError("unmatched histories or invalid provenance")
    rows = [json.loads(line) for line in raw.splitlines()]
    numbers = episode_numbers(cfg, "mechanism", 1, offset, 32)
    labels = [(s, n) for s in cfg["scenarios"] for n in numbers]
    expected = [(arm, case, number) for arm in order for case, number in labels]
    if len(expected) != len(rows):
        raise ValueError("incomplete result grid")
    for row, key in zip(rows, expected, strict=True):
        if (
            (row["arm"], row["scenario"], row["episode_seed"]) != key
            or row["artifact_sha256"] != meta["arms"][row["arm"]]["artifact"]
            or row["world"] != meta["world"]
            or row["motion"] != meta["motion"]
            or row["train_seed"] != 1
            or row["commit"] != meta["revision"]
            or row["run_id"] != "mechanism"
            or row["collision"] != (row["contact"] != "none")
            or not 0 <= row["command_m_s"] <= 0.5
        ):
            raise ValueError("misaligned arm, episode or outcome")
    profiles = {k: meta["arms"][k] for k in order}
    if meta["effects"] != compare(rows, [n for _, n in labels], profiles):
        raise ValueError("recorded summaries disagree with episodes")
    return meta, rows


def contrast(groups, order, bootstrap):
    """Difference of the two paired effects, clustered by seed across motions."""
    a, b, c, d = order[:4]
    contrasts = [(a, b), (c, d), (b, d), (a, c), (a, d)]
    if "control" in order:
        contrasts.append(("control", d))
    by = {x + "->" + y: paired(groups[x], groups[y]) for x, y in contrasts}
    effects = {}
    for k in ("success", "collision"):
        aggregate = {}
        for row in zip(*(groups[key] for key in (a, b, c, d)), strict=True):
            seeds = {r["episode_seed"] for r in row}
            if len(seeds) != 1:
                raise ValueError("unmatched seed")
            u, v, w, z = [int(r[k]) for r in row]
            aggregate.setdefault(row[0]["episode_seed"], []).append((z - w) - (v - u))
        per_seed = np.array([np.mean(aggregate[s]) for s in sorted(aggregate)])
        if len(per_seed) != bootstrap.shape[1]:
            raise ValueError("incomplete seed cluster")
        distribution = per_seed[bootstrap].mean(1)
        effects[k] = dict(
            interaction_pp=float(100 * per_seed.mean()),
            descriptive_95_pp=(100 * np.quantile(distribution, [0.025, 0.975])).tolist(),
        )
    return dict(simple=by, interaction=effects)


def report(paths):
    cfg, _ = settings()
    pool, files, cells = [], [], set()
    identity = None
    for path in paths:
        meta, rows = unpack(path)
        cell = meta["world"], meta["motion"]
        info = {
            k: meta.get(k)
            for k in (
                "revision",
                "protocol",
                "seed",
                "offset",
                "vectors",
                "arms",
                "extra",
                "algorithm",
                "capacity",
                "parent",
                "control",
                "summation",
            )
        }
        if cell in cells or identity is not None and info != identity:
            raise ValueError("mixed studies or duplicate cells")
        cells.add(cell)
        identity = info
        files.append(
            dict(
                world=cell[0],
                motion=cell[1],
                sha256=file_sha256(path),
                episodes=meta["episodes"],
                aligned_pairs=meta["aligned_pairs"],
                short_collision_steps=meta["short_collision_steps"],
                unequal_terminal_pairs=meta["unequal_terminal_pairs"],
                target_pose_error=meta["target_pose_error"],
                unequal_terminal_pose_gap=meta["unequal_terminal_pose_gap"],
            )
        )
        pool.extend(rows)
    if cells != {(w, m) for w in cfg["worlds"] for m in cfg["motions"]}:
        raise ValueError("need both motions in both worlds")
    order, _ = design(meta)
    boot = np.random.default_rng(3904).integers(0, 32, (20000, 32))
    result = {}
    for world in cfg["worlds"]:
        for scenario in cfg["scenarios"]:
            subset = [r for r in pool if r["world"] == world and r["scenario"] == scenario]
            groups = {k: [r for r in subset if r["arm"] == k] for k in order}
            stats = {}
            for name, rows in groups.items():
                stats[name] = summary(rows)[scenario]
                stats[name]["mean_command_m_s"] = sum(r["command_m_s"] for r in rows) / len(rows)
            result[world + "/" + scenario] = dict(counts=stats, **contrast(groups, order, boot))
    return dict(
        split="mechanism",
        files=files,
        identity=identity,
        cells=result,
        cluster="episode seed across two motions",
        repeats=20000,
        rng=3904,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("archives", type=Path, nargs=4)
    args = parser.parse_args()
    result = report(args.archives)
    print("EFFECTS", write_new(args.out, result))
    for key, row in result["cells"].items():
        print(key, [(k, x["success"], x["collision"]) for k, x in row["counts"].items()])
