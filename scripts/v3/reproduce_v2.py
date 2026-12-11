"""Download pinned public data as needed, audit the V2 archive and recompute failure counts."""

import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

RELEASES = "https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/research-v2-"
ASSETS = {
    "final": {
        "v2_formal_2d_evidence_seeds_1_5.tar.gz": (
            "361a02e54be9e6adba54ea2ff19561b0c7c5a9626c6de51b444c16f72e2c3340"
        ),
        "v2_formal_2d_statistics.tar.gz": (
            "61630866644ee9685a72140c0af8d38eae07b43caffa336721aee0a42e79a43c"
        ),
    },
    "collision-check": {
        "v2_collision_check.tar.gz": (
            "a2ea5e097d6d21ab0f6d1d9b57f044f61a980bbd661737809f86d563c29e3c72"
        )
    },
    "formal": {
        "v2_formal_2060_weights.tar.gz": (
            "8b27c7edf782b22d3c8637de7214d3fd50cb7c08c829d39dd0cff15d535b842e"
        ),
        "v2_formal_4060_weights.tar.gz": (
            "6c025b09c23e7f4f2742dba2a0b06098ace8000c523b1610254d34eb7547b784"
        ),
        "v2_formal_4070_weights.tar.gz": (
            "ca4ec04597d7e28d8cde674f3ee403fed89dc1ccb5f64985273c372f33642e01"
        ),
        "v2_formal_gputw3090_weights.tar.gz": (
            "c192061f8c4d9ebb493657807cf57e7595e57321f51ec60791bfb781612f0345"
        ),
    },
}
VARIANTS = ("VO2", "V2", "O2", "RW2", "ER2", "GRU2")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root):
    for line in (root / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError(f"bad checksum {path}")


def extract(path, raw):
    with tarfile.open(path, "r:gz") as tar:
        if not all(m.isfile() or m.isdir() for m in tar):
            raise ValueError("links and devices are not data")
        tar.extractall(raw, filter="data")


def prepare(root, fetch):
    raw = root / "raw"
    if fetch:
        raw.mkdir(parents=True, exist_ok=False)
    for release, assets in ASSETS.items():
        for name, expected in assets.items():
            path = root / name
            if fetch and not path.exists():
                with urllib.request.urlopen(f"{RELEASES}{release}/{name}", timeout=120) as source:
                    with path.with_suffix(".part").open("wb") as output:
                        shutil.copyfileobj(source, output)
                if digest(path.with_suffix(".part")) != expected:
                    raise ValueError(f"download checksum failed {name}")
                path.with_suffix(".part").replace(path)
            if digest(path) != expected:
                raise ValueError(f"invalid archive {name}")
            if fetch:
                extract(path, raw)
    verify(raw)
    verify(raw / "collision_check")
    for i in range(1, 6):
        if fetch:
            extract(raw / f"seed_{i}.tar.gz", raw)
        verify(raw / f"seed_{i}")
        for v, stage in product(VARIANTS, (1, 2)):
            verify(raw / v / f"seed_{i}" / f"stage{stage}" / "final")
    return raw


def key(row):
    return tuple(
        row[k] for k in ("variant", "train_seed", "world", "scenario", "motion", "episode_seed")
    )


def read(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def index(rows):
    mapping = {}
    for r in rows:
        identifier = key(r)
        if identifier in mapping:
            raise ValueError(f"duplicate {identifier}")
        mapping[identifier] = r
    return mapping


def audit(raw):
    episodes = {}
    secondary = {}
    n_rows = Counter()
    for i in range(1, 6):
        folder = raw / f"seed_{i}"
        hashes = {v: digest(raw / v / f"seed_{i}" / "stage2/final/SHA256SUMS") for v in VARIANTS}
        for r in read(folder / "episodes.jsonl"):
            n_rows["episodes"] += 1
            if r["variant"] in hashes and r["run_id"].endswith(":main"):
                if hashes[r["variant"]] != r["artifact_sha256"] or key(r) in episodes:
                    raise ValueError("mismatched checkpoint or duplicate record")
                episodes[key(r)] = r
        for r in read(folder / "secondary.jsonl"):
            n_rows["secondary"] += 1
            if r["run"] == "main" and r["variant"] in hashes:
                if key(r) in secondary:
                    raise ValueError("duplicate secondary")
                secondary[key(r)] = r
    expected = {
        (v, i, w, s, m, 2000000000 + 100000 * i + e)
        for v, i, w, s, m, e in product(
            VARIANTS,
            range(1, 6),
            ("wind", "v1compat"),
            ("normal", "occlusion", "noise", "conflict"),
            ("wander", "curved"),
            range(100),
        )
    }
    if episodes.keys() != expected or secondary.keys() != expected:
        raise ValueError("incomplete historical grid")
    for k, r in episodes.items():
        if any(secondary[k][field] != r[field] for field in ("success", "collision")):
            raise ValueError("main and secondary disagree")
    result = {"counts": dict(n_rows), "main": len(episodes), "variants": {}}
    for v in VARIANTS:
        all_rows = [r for k, r in episodes.items() if k[0] == v]
        rows = [r for k, r in secondary.items() if k[0] == v and k[2:4] == ("wind", "occlusion")]
        result["variants"][v] = {
            "overall_success": sum(r["success"] for r in all_rows),
            "overall_collision": sum(r["collision"] for r in all_rows),
            "wind_occlusion": {
                "survivor_window": mean(
                    r["during_tracking_fraction"] for r in rows if r["during_steps"]
                ),
                "nominal_window": mean(
                    (r["during_tracking_fraction"] or 0) * r["during_steps"] / 600 for r in rows
                ),
                "motions": {
                    m: {
                        f: sum(r[f] for r in rows if r["motion"] == m)
                        for f in ("success", "collision")
                    }
                    for m in ("curved", "wander")
                },
            },
        }
    result["wind_occlusion_pairs"] = {
        f: dict(
            Counter(
                f"{int(r[f])}{int(episodes[('V2', *k[1:])][f])}"
                for k, r in episodes.items()
                if k[0] == "VO2" and k[2:4] == ("wind", "occlusion")
            )
        )
        for f in ("success", "collision")
    }
    cf = raw / "collision_check"
    replay, altered = [
        index(read(cf / f"{tag}_full" / "episodes.jsonl")) for tag in ("formal", "pass")
    ]
    if replay.keys() != altered.keys() or replay.keys() != {
        k for k in expected if k[0] in ("VO2", "V2") and k[2] == "wind"
    }:
        raise ValueError("counterfactual pairing failed")
    result["replay_disagreements"] = {
        f: sum(r[f] != episodes[k][f] for k, r in replay.items()) for f in ("success", "collision")
    }
    contacts = Counter()
    for k, r in replay.items():
        if k[3] == "occlusion" and r["collision"]:
            if r["collision_target"] == r["collision_wall"]:
                raise ValueError("ambiguous contact")
            source = "target" if r["collision_target"] else "wall"
            contacts[f"{k[0]}/{k[4]}/{source}"] += 1
            if altered[k]["success"]:
                contacts[f"{k[0]}/{k[4]}/{source}/recovered"] += 1
    result["replay_contacts"] = dict(contacts)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--fetch", action="store_true", help="fetch and unpack into a fresh root/raw"
    )
    args = parser.parse_args()
    print(json.dumps(audit(prepare(args.root, args.fetch)), indent=2, sort_keys=True))
