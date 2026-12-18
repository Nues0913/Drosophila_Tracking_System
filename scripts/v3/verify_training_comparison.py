"""Rebuild CPU screening decisions from individual rows and timing receipts.

No runner, model loading or program from the research batch is imported.
This verifier reads only explicitly named stages. For each stage it derives the
roster from preceding verified decisions, before opening any later evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

STAGES = ("screen", "confirm", "reserved")
CANDIDATES = tuple("paired vector held silent kernel align iso plane contrast marginal".split())
REFERENCE = "07c6603e75cf08e64a7d7a8a076fc723baeec19dfe19e1dda63fd42cf23047c6"
FROZEN = "2feb15e9bbbfe681f532bb7f0cb7e641ccdf74ded616b08c4ecf285459db89ba"
COMMIT = "204f5d3ebd87c1fe751f3b151d52e3a8dc974c25"
SAMPLE = "a7763512e701d94eb1815c153cce33d19cf139c561597374cc8812100ef2831f"
PLAN = "fee2cdcc464c3519e3d1df45e64c9190547a58167e399e0975b1e866881689a4"
COLLECT = "1ea889201f6801ba214c22b0c9868101737c4a5f844d22fca442fd006f6fde29"
RUNNER = "9ea2191a06554ffb38f015683627f1a9126160b32628397e49e3cec1110a775d"
RANK = "6582eb005c645fc40475dce7082af01fd47f4fdf8413173165dc5d05dd2cf471"
PASSIVE = "a41cfa065a6222771595e1d46a299c258bb37051d07f278d7b629964b0b83fca"
EXACT = "8b1dd5180b04e2a7c684500c9e080b877245a5934bddb95afa3a19b4297bb547"
PRODUCTS = "5eef8d847b6d3ef54c884c6ce01e7507edb1fdd5da56314b6a0850368dbc17d7"
PASS = "d22ae0ebd703587a5463b5b2982f4085f35d9bd173cd61fabbe574c77e36afd1"
CALLS = {"45669x128": 6000, "8792x64": 6000}


def valid(condition, reason):
    if not condition:
        raise ValueError(reason)


def checksum(path):
    valid(path.is_file() and not path.is_symlink(), f"bad path {path.name}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    valid(path.is_file() and not path.is_symlink(), f"bad path {path.name}")

    def unique(pairs):
        d = dict(pairs)
        valid(len(d) == len(pairs), "duplicate fields")
        return d

    def invalid(_):
        raise ValueError("nonfinite record")

    return json.loads(path.read_text(), object_pairs_hook=unique, parse_constant=invalid)


def consistent(a, b):
    if type(b) is dict:
        return type(a) is dict and set(a) == set(b) and all(consistent(a[k], b[k]) for k in b)
    if type(b) is list:
        return (
            type(a) is list
            and len(a) == len(b)
            and all(consistent(x, y) for x, y in zip(a, b, strict=True))
        )
    if type(b) is float:
        return type(a) is float and math.isclose(a, b, rel_tol=2e-11, abs_tol=1.0e-14)
    return type(a) is type(b) and a == b


@dataclass(frozen=True)
class Episode:
    success: int
    contact: int
    far: int
    direction: int
    target: int
    wall: int
    both: int
    tracked: int

    @property
    def category(self):
        return (self.success, self.contact, self.far, self.direction).index(1)


def decode(row):
    valid(
        type(row) is list and len(row) == 5 and all(type(v) is int for v in row), "integer episode"
    )
    n, k, hit, flag, d = row
    valid(
        0 <= k <= d <= n <= 1200 and n > 0 and 0 <= hit <= 3 and (n == 1200 or hit > 0),
        "timing or contact",
    )
    valid(flag == int(hit == 0 and k >= 960), "success drift")
    far = int(hit == 0 and d < 960)
    return Episode(
        flag, int(hit > 0), far, int(hit == 0 and k < 960 <= d), hit & 1, hit >> 1, int(hit == 3), k
    )


def groups(world, row, move):
    valid(
        world in ("wind", "puff") and 0 <= row < 64 and type(move) is int and move in (0, 1),
        "sampling",
    )
    if row < 40:
        return (world, world + ("-curve", "-wander")[move]), 0
    ix = 1 + int(row >= 48) + int(row >= 60)
    label = ("hidden", "normal", "noise", "decoy")[ix]
    return (label, "visible", f"{world}-{label}", f"{world}-visible"), ix


def facts(rows):
    f = {k: sum(getattr(row, k) for row in rows) for k in Episode.__annotations__}
    f["tracking"] = f["tracked"] / (len(rows) * 1200)
    return f


def differences(pairs, uncertain):
    n = len(pairs)
    valid(n > 0, "empty sampling cell")
    a, b, group = zip(*pairs, strict=True)
    left = facts(a)
    right = facts(b)
    summary = dict(
        n=n, reference=left, candidate=right, change={k: right[k] - left[k] for k in left}
    )
    matrix = [[0] * 4 for _ in range(4)]
    for x, y in zip(a, b, strict=True):
        matrix[x.category][y.category] += 1
    fields = ("success", "contact", "far", "tracking")
    for i, key in enumerate(fields[:3]):
        plus = right[key] - matrix[i][i]
        minus = left[key] - matrix[i][i]
        prob = 1.0 if plus + minus == 0 else float(binomtest(plus, plus + minus).pvalue)
        summary[key] = dict(increase=plus, decrease=minus, exact_two_sided=prob)
    if uncertain:
        rng = np.random.default_rng(20261218)
        parts = defaultdict(list)
        for x, y, g in pairs:
            parts[g].append(
                [y.success - x.success, y.contact - x.contact, y.far - x.far, y.tracked - x.tracked]
            )
        total = np.zeros((9999, 4), np.int64)
        for key in sorted(parts):
            vals = np.array(parts[key])
            for i in range(0, len(total), 256):
                block = total[i : i + 256]
                index = rng.integers(len(vals), size=(len(block), len(vals)))
                block += vals[index].sum(axis=1)
        total = np.sort(total, axis=0)
        # Linearly interpolate the two percentiles following NumPy's default.
        low = 0.05 * total[249] + 0.95 * total[250]
        high = 0.95 * total[9748] + 0.05 * total[9749]
        vals = np.column_stack((low, high)) / (n * np.array([1, 1, 1, 1200])[:, None])
        summary["paired_95"] = dict(zip(fields, vals.tolist(), strict=True))
    return summary, matrix


def extract(meta, index, tag, key):
    loc = 56800 + 64 * index
    world = "puff" if index % 4 == 3 else "wind"
    expected = dict(
        tag=tag,
        index=index,
        seed=1,
        offset=loc,
        seq=list(range(1210100000 + loc, 1210100064 + loc)),
        plan=SAMPLE,
        source=COLLECT,
        revision=COMMIT,
        frozen=FROZEN,
        hash=key,
        world="v1compat" if world == "puff" else "wind",
    )
    valid(all(consistent(meta[k], v) for k, v in expected.items()), "wrong model or rows")
    valid(len(meta["motion"]) == len(meta["rows"]) == 64, "incomplete block")
    records = [decode(row) for row in meta["rows"]]
    for i, m in enumerate(meta["motion"]):
        groups(world, i, m)
    for label, start, stop in (
        ("hidden", 0, 40),
        ("normal", 40, 48),
        ("noise", 48, 60),
        ("distractor", 60, 64),
    ):
        v = facts(records[start:stop])
        valid(
            consistent(
                meta[label],
                [
                    v["success"],
                    v["contact"],
                    v["far"],
                    round(v["tracked"] / (stop - start) / 1200, 6),
                ],
            ),
            "block summary",
        )
    return world, records


def compare(rows, uncertain=False):
    summary = {}
    transfers = {}
    for k, pairs in rows.items():
        summary[k], transfers[k] = differences(pairs, uncertain)
    return summary, transfers


def priority(name, summary):
    def change(k):
        return summary[k]["change"]

    w = summary["wind"]["candidate"]
    v = summary["visible"]["candidate"]
    score = change("wind")["success"]
    score += sum(min(0, change(k)["success"]) for k in ["normal", "noise"])
    score -= sum(max(0, change(k)["contact"]) for k in ["wind", "visible"])
    return [
        -score,
        -w["success"],
        w["contact"],
        w["far"],
        -summary["wind-wander"]["candidate"]["success"],
        -summary["puff"]["candidate"]["success"],
        -v["success"],
        v["contact"],
        -w["tracked"],
        name,
    ]


class Evidence:
    def __init__(self, root):
        self.root = root
        self.hashes = {}
        fixed = {
            "analysis/collect_cpu.py": COLLECT,
            "analysis/fastcollect.py": RUNNER,
            "analysis/passive.py": PASSIVE,
            "analysis/cpuexact.py": EXACT,
            "analysis/cpu_ranking.py": RANK,
            "records/本機收集比較預定.md": PLAN,
            "records/cpu-sampling.txt": SAMPLE,
            "records/product-compare.json": PRODUCTS,
            "records/passive-smoke.json": PASS,
        }
        valid(all(self.digest(name) == sig for name, sig in fixed.items()), "changed experiment")
        base = self.entries("conflict", 0, REFERENCE)
        for tag in ("repeat", "quickcheck"):
            replay = self.entries(tag, 0, REFERENCE)
            valid(replay == base, "reference replay differs")

    def digest(self, name):
        x = checksum(self.root / name)
        valid(self.hashes.setdefault(name, x) == x, "file changed during verification")
        return x

    def metadata(self, path):
        name = "records/" + path + ".json"
        self.digest(name)
        return read(self.root / name)

    def policy(self, tag):
        fit = self.metadata("iter-" + tag)
        anchor = self.digest("raw/iter-" + tag + ".npz")
        valid(
            fit["tag"] == tag
            and fit["sha256"] == anchor
            and fit["stability"]["certified"] is True
            and 0 <= fit["stability"]["absolute_ratio"] < 1.0,
            "unverified weights",
        )
        for world in ["wind", "puff"]:
            key = f"long-{world}-{tag}"
            d = self.metadata(key)
            valid(
                d["case"] == world
                and d["seed"] == 1
                and d["tag"] == tag
                and d["fit"] == anchor
                and d["dynamics"] == d["neutral"]["dynamics"] == fit["dynamics"]
                and d["frozen_actual"] == d["frozen_expected"] == FROZEN
                and d["neutral"]["eligible"] is True
                and d["neutral"]["finite_64s"] is True
                and d["sha256"] == self.digest("raw/" + key + ".npz"),
                "unstable or mismatched replay",
            )
        return fit["dynamics"]

    def entries(self, tag, index, key):
        name = f"{tag}-{index}"
        row = self.metadata("cpu/" + name)
        world, records = extract(row, index, tag, key)
        digest = self.hashes["records/cpu/" + name + ".json"]
        if tag == "conflict" and 1 <= index <= 3:
            for label in ["sense", "diagnostic"]:
                prefix = f"cpu-{label}-{index}"
                a = self.metadata(prefix)
                valid(
                    a["steps"] == 1200
                    and a["calls"] == CALLS
                    and a["source"] == PASSIVE
                    and a["actor"] == key
                    and a["result"] == digest
                    and a["frozen"] == FROZEN
                    and a["world"] == row["world"]
                    and a["index"] == index
                    and a["proof"] == self.metadata("passive-smoke")
                    and a["sha"] == self.digest("raw/" + prefix + ".npz"),
                    "passive capture",
                )
        elif tag != "repeat" and (tag != "conflict" or index != 0):
            a = self.metadata("fast/" + name)
            valid(
                a["trial"] == digest
                and a["sparse_calls"] == CALLS
                and a["runtime"] == RUNNER
                and a["frames"] == 1200
                and a["sparse"] == PRODUCTS
                and a["weight"] == key
                and a["cpu"] > 0
                and a["wall"] > 0,
                "incomplete acceleration receipt",
            )
        return world, records, row["motion"]

    def count(self, ids, policies, uncertain=False):
        raw = {}
        for j in ids:
            w, b, m = self.entries("conflict", j, REFERENCE)
            for key, digest in policies.items():
                world, c, motion = self.entries(key, j, digest)
                valid(w == world and m == motion, "unpaired world or motion")
                pool = raw.setdefault(key, defaultdict(list))
                for i, (x, y, move) in enumerate(zip(b, c, m, strict=True)):
                    labels, case = groups(w, i, move)
                    for cell in labels:
                        pool[cell].append((x, y, (w, case, move)))
        results = {}
        maps = {}
        for key, by_group in raw.items():
            results[key], maps[key] = compare(by_group, uncertain)
        return results, maps

    def run(self, stop):
        valid(stop in STAGES, "unknown stage")
        bank = CANDIDATES
        prior = None
        archive = {}
        for stage, indices, limit in zip(
            STAGES, (range(4), range(8), range(8, 16)), (3, 1, 0), strict=True
        ):
            ids = list(indices)
            authorities = {tag: self.policy(tag) for tag in bank}
            valid(len({REFERENCE, *authorities.values()}) == len(bank) + 1, "duplicate controller")
            stats, maps = self.count(ids, authorities, stage == "reserved")
            path = "stat-" + stage
            saved = self.metadata(path)
            priority_by_name = {key: priority(key, v) for key, v in stats.items()}
            ranking = sorted(bank, key=priority_by_name.get)
            elements = [f"{tag}-{j}.json" for j in ids for tag in ("conflict", *bank)]
            expected = dict(
                stage=stage,
                program=RANK,
                ids=ids,
                plan=PLAN,
                registration=SAMPLE,
                prior=prior,
                inputs={n: self.hashes["records/cpu/" + n] for n in elements},
                weights={"conflict": REFERENCE, **authorities},
                statistics=stats,
                priority=priority_by_name,
                order=ranking,
                advance=ranking[:limit],
            )
            valid(consistent(saved, expected), f"submitted summary differs for {stage}")
            prior = self.hashes["records/" + path + ".json"]
            archive[stage] = dict(
                sha=prior,
                order=ranking,
                advance=ranking[:limit],
                transition=maps,
                statistics=stats,
                priority=priority_by_name,
            )
            if stage == "confirm":
                # Exclude the four screening blocks from this extra descriptive report.
                new, trans = self.count(list(range(4, 8)), authorities)
                archive["confirm_new"] = dict(transition=trans, statistics=new)
            if stage == stop:
                break
            bank = ranking[:limit]
        return dict(plan=PLAN, through=stop, stages=archive, inputs=self.hashes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--through", choices=STAGES, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    results = Evidence(args.root).run(args.through)
    with args.out.open("x") as f:
        json.dump(results, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
