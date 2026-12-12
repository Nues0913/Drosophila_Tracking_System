"""Audit and compare matched development episodes. No formal data are accepted."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV, episode_numbers, settings, summary

KEYS = ("world", "motion", "scenario", "episode_seed")
CONDITIONS = ("normal", "occlusion", "noise", "conflict")


def validate(meta, records):
    cfg, _ = settings()
    key = (meta["world"], meta["motion"])
    if (
        meta["split"] != "development"
        or meta["protocol"] != file_sha256(DEV)
        or key[0] not in cfg["worlds"]
        or key[1] not in cfg["motions"]
        or meta["n"] < 1
        or meta["summary"] != summary(records)
    ):
        raise ValueError("invalid development results")
    ids = episode_numbers(cfg, "development", meta["seed"], meta["offset"], meta["n"])
    expected = {(*key, c, e) for c in CONDITIONS for e in ids}
    for r in records:
        row = tuple(r[k] for k in KEYS)
        if (
            row not in expected
            or r["run_id"] != "development"
            or r["train_seed"] != meta["seed"]
            or r["commit"] != meta["revision"]
            or r["artifact_sha256"] != meta["dynamics"]
            or r["variant"] != meta["variant"]
            or r["collision"] != (r["contact"] != "none")
            or (r["success"] and (r["collision"] or r["steps"] != 1200))
        ):
            raise ValueError("overlap, missing seed, or mixed artifacts")
        expected.remove(row)
    if expected:
        raise ValueError("partial development sample")
    return key


def load_grid(archives):
    grid = {}
    meta_identity = None
    items = []
    for name in archives:
        with zipfile.ZipFile(name) as z:
            members = [p for p in z.namelist() if p.endswith("/manifest.json")]
            if not members:
                raise ValueError("no manifest")
            for member in members:
                meta = json.loads(z.read(member))
                body = z.read(member.removesuffix("manifest.json") + "episodes.jsonl")
                if hashlib.sha256(body).hexdigest() != meta["episodes"]:
                    raise ValueError("invalid episodes digest")
                rows = [json.loads(line) for line in body.splitlines()]
                key = validate(meta, rows)
                identity = {
                    k: meta[k]
                    for k in (
                        "seed",
                        "n",
                        "offset",
                        "dynamics",
                        "parent",
                        "parent_variant",
                        "variant",
                    )
                }
                if key in grid or meta_identity is not None and meta_identity != identity:
                    raise ValueError("mixed or duplicate evaluation cell")
                meta_identity = identity
                grid[key] = rows
                items.append(
                    dict(
                        source=file_sha256(name),
                        manifest=member,
                        episodes=meta["episodes"],
                        revision=meta["revision"],
                    )
                )
    return grid, meta_identity, items


def paired(a, b):
    before = {tuple(r[k] for k in KEYS): r for r in a}
    after = {tuple(r[k] for k in KEYS): r for r in b}
    if not a or len(before) != len(a) or len(after) != len(b) or set(before) != set(after):
        raise ValueError("cannot align development episodes")

    def outcome(r):
        return "success" if r["success"] else ("miss" if not r["collision"] else r["contact"])

    transition = {}
    for k, r in before.items():
        x = outcome(r) + "->" + outcome(after[k])
        transition[x] = transition.get(x, 0) + 1
    return dict(
        n=len(a),
        transitions=transition,
        success_pp=100 * (sum(r["success"] for r in b) - sum(r["success"] for r in a)) / len(a),
        collision_pp=100
        * (sum(r["collision"] for r in b) - sum(r["collision"] for r in a))
        / len(a),
    )


def compare(first, second):
    a, i, refs = load_grid(first)
    b, j, models = load_grid(second)
    if (
        not a
        or set(a) != set(b)
        or any(i[k] != j[k] for k in ("seed", "n", "offset", "parent", "parent_variant"))
    ):
        raise ValueError("development grids do not match")
    out = {}
    for world in sorted({w for w, m in a}):
        results = []
        for x in (a, b):
            results.append([r for k, v in x.items() if k[0] == world for r in v])
        out[world] = dict(
            before=summary(results[0]),
            after=summary(results[1]),
            paired={
                c: paired(*[[r for r in v if r["scenario"] == c] for v in results])
                for c in CONDITIONS
            },
            motions={
                m: {
                    c: paired(
                        [r for r in a[w, m] if r["scenario"] == c],
                        [r for r in b[w, m] if r["scenario"] == c],
                    )
                    for c in CONDITIONS
                }
                for w, m in sorted(a)
                if w == world
            },
        )
    return dict(before=i, after=j, files=[refs, models], split="development", worlds=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after"):
        parser.add_argument("--" + key, nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.before, args.after)
    print(write_new(args.out, report))
    for w, result in report["worlds"].items():
        for c, v in result["paired"].items():
            print(w, c, v["n"], v["success_pp"], v["collision_pp"], result["after"][c]["contact"])
