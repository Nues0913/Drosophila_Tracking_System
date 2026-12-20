"""Check the published counts and paired outcomes using only the Python standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs" / "v3"
TABLES = "固定配方統計"
INVENTORY_SHA256 = "17b85440d654ead3616c0d8a893784021b5b01216b39d076fffc4e98ba923eaa"
EVIDENCE_FILES = {
    "summary.md": "固定配方結果.md",
    "validation.html": "固定配方比較.html",
    "decisions.json": f"{TABLES}/decisions.json",
    "endpoints.csv": f"{TABLES}/endpoints.csv",
    **{
        f"analysis/{name}.csv": f"{TABLES}/{name}.csv"
        for name in ("counts", "transitions", "tests", "intervention-windows")
    },
}
MODELS = ("VO3", "VO2", "V3", "O3", "RW3", "ER3", "GRU2", "VO-late")
SEEDS = ("1", "2", "3", "4", "5")
WORLDS = ("wind", "v1compat")
MOTIONS = ("curved", "wander")
SCENES = ("normal", "noise", "conflict", "occlusion")
CONTACT = ("target", "wall", "both")
OUTCOMES = ("success", *CONTACT, "too_far", "other_miss")
COUNT_KEYS = ("variant", "train_seeds", "world", "scenario", "motion")
PAIR_KEYS = ("train_seed", "world", "motion", "VO2", "VO3")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def compare_files(inventory: Path, docs: Path) -> None:
    """The pinned inventory belongs to the published verification.zip, not a live training run."""
    raw = inventory.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == INVENTORY_SHA256, "unexpected evidence inventory")
    index = json.loads(raw)["files"]
    for member, name in EVIDENCE_FILES.items():
        data = (docs / name).read_bytes()
        actual = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        require(index[member] == actual, f"file differs from the release: {name}")


def table(path: Path, keys: tuple[str, ...], fields: tuple[str, ...]) -> dict:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        header = reader.fieldnames or []
        require(len(set(header)) == len(header), f"duplicate column in {path.name}")
        require(set(keys + fields) <= set(header), f"missing column in {path.name}")
        for row in reader:
            require(None not in row and None not in row.values(), f"uneven row in {path.name}")
            key = tuple(row[k] for k in keys)
            require(key not in rows, f"duplicate cell {key}")
            values = {field: int(row[field]) for field in fields}
            require(min(values.values()) >= 0, f"negative count in {key}")
            rows[key] = values
    return rows


def counts(path: Path) -> dict:
    """Validate aggregated rows against the 640 single-seed, single-motion cells."""
    fields = ("n", "contact", *OUTCOMES)
    rows = table(path, COUNT_KEYS, ("n_seeds", *fields))
    groups = {s: (s,) for s in SEEDS}
    groups.update(all=SEEDS, without_seed1=SEEDS[1:])
    moves = {"both": MOTIONS, **{m: (m,) for m in MOTIONS}}
    grid = set(product(MODELS, groups, WORLDS, SCENES, moves))
    require(rows.keys() == grid, "incomplete or unexpected count grid")
    for key, row in rows.items():
        model, group, world, scene, motion = key
        seeds = groups[group]
        require(row["n_seeds"] == len(seeds), f"seed count in {key}")
        require(row["n"] == 100 * len(seeds) * len(moves[motion]), f"episode count in {key}")
        require(sum(row[k] for k in OUTCOMES) == row["n"], f"outcome partition in {key}")
        require(sum(row[k] for k in CONTACT) == row["contact"], f"contacts in {key}")
        if len(seeds) > 1 or motion == "both":
            cells = [rows[model, s, world, scene, m] for s, m in product(seeds, moves[motion])]
            for field in fields:
                require(row[field] == sum(c[field] for c in cells), f"aggregate {field} in {key}")
    return rows


def transitions(path: Path, rows: dict) -> dict:
    """Reconstruct both margins per paired stratum, retaining cells with zero episodes."""
    pairs = table(path, PAIR_KEYS, ("n",))
    grid = set(product(SEEDS, WORLDS, MOTIONS, OUTCOMES, OUTCOMES))
    require(pairs.keys() == grid, "incomplete or unexpected transition grid")
    stats = {}
    for s, w, m in product(SEEDS, WORLDS, MOTIONS):
        old, new, changes = Counter(), Counter(), Counter()
        for a, b in product(OUTCOMES, repeat=2):
            n = pairs[s, w, m, a, b]["n"]
            old[a] += n
            new[b] += n
            if a != "success" and b == "success":
                changes["gained"] += n
            if a == "success" and b != "success":
                changes["lost"] += n
            if a in CONTACT:
                changes[b] += n
        for model, margin in (("VO2", old), ("VO3", new)):
            cell = rows[model, s, w, "occlusion", m]
            require(all(margin[k] == cell[k] for k in OUTCOMES), f"{model} margin {s}/{w}/{m}")
        stats[s, w, m] = changes
    return stats


def report(rows: dict, stats: dict) -> str:
    lines = ["Occlusion: counts per model, matched within seed and motion"]
    for w, label in zip(WORLDS, ("Wind", "Puff"), strict=True):
        for group, seeds in (("all", SEEDS), ("without_seed1", SEEDS[1:])):
            old, new, visual = (
                rows[v, group, w, "occlusion", "both"] for v in ("VO2", "VO3", "V3")
            )
            changes = Counter()
            for s, m in product(seeds, MOTIONS):
                changes.update(stats[s, w, m])
            gain = new["success"] - old["success"]
            require(changes["gained"] - changes["lost"] == gain, f"unbalanced {label} successes")
            lines.append(f"{label} {group} (n={old['n']}): VO2 -> VO3")
            lines.append(
                "  "
                + ", ".join(f"{k} {old[k]} -> {new[k]}" for k in ("success", "contact", "too_far"))
            )
            lines.append(
                f"  gained {changes['gained']}, lost {changes['lost']}, "
                f"contact -> success {changes['success']}, contact -> too_far {changes['too_far']}"
            )
            lines.append(f"  visual V3 -> VO3: success {visual['success']} -> {new['success']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, help="inventory.json from verification.zip")
    args = parser.parse_args()
    if args.inventory is not None:
        compare_files(args.inventory, DOCS)
        print("MATCHED_RELEASE_FILES", len(EVIDENCE_FILES))
    rows = counts(DOCS / TABLES / "counts.csv")
    stats = transitions(DOCS / TABLES / "transitions.csv", rows)
    print(report(rows, stats))
    print("CHECKED_COUNTS", len(rows), "rows,", len(stats), "paired strata")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        sys.exit(f"Invalid result tables: {exc}")
