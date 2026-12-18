"""Recount previous interventions by motion and world without using any E1 trajectories."""

import argparse
import hashlib
import json
import math
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

V = ("intact", "v18", "v20", "v22", "speed_lag", "turn_lag")
CONTACT = {"wall", "target", "both"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def paired(rows, kind):
    # Descriptive paired evidence. Counts are not new independent replications.
    a = [r["intact"] for r in rows]
    b = [r[kind] for r in rows]
    flow = Counter(u + "->" + v for u, v in zip(a, b, strict=True))
    out = Counter(b)
    gained = sum(u != "success" and v == "success" for u, v in zip(a, b, strict=True))
    lost = sum(u == "success" and v != "success" for u, v in zip(a, b, strict=True))
    require(gained - lost == out["success"] - a.count("success"), "inconsistent transition counts")
    # Under H0 of exchangeable paired outcomes, conditional discordances give a
    # symmetric binomial. Evaluate the fraction exactly before serialization.
    m = gained + lost
    p = min(
        Fraction(1), Fraction(2 * sum(math.comb(m, k) for k in range(min(gained, lost) + 1)), 2**m)
    )
    return dict(
        n=len(rows),
        success=out["success"],
        contacts=sum(k in CONTACT for k in b),
        target=out["target"],
        wall=out["wall"],
        both=out["both"],
        too_far=out["too_far"],
        other=out["other"],
        gained=gained,
        lost=lost,
        paired_p_unadjusted=float(p),
        flow=dict(sorted(flow.items())),
    )


def panel(rows):
    k = V[:4]
    count = {v: paired(rows, v) for v in V}
    returns = dict(Counter("".join("1" if r[v] == "success" else "0" for v in k) for r in rows))
    oracle = len(rows) - returns.get("0000", 0)
    return dict(
        events=count, oracle=oracle, blind=max(count[v]["success"] for v in k), masks=returns
    )


def verified_member(archive, manifest, key):
    data = archive.read(key)
    require(hashlib.sha256(data).hexdigest() == manifest[key], "invalid intervention member")
    return json.loads(data)


def run(root):
    archive = {}
    tables = {}
    matched = {}
    for mod in ("av", "ap", "a3"):
        groups = {"wind": [], "v1compat": []}
        details = {}
        for cell in range(4):
            world = "wind" if cell < 2 else "v1compat"
            motion = "curved" if cell % 2 == 0 else "wander"
            name = f"{mod}-baseline-{cell}-closed.zip"
            path = root / "raw" / name
            info = json.loads((root / "receipts/raw" / (name + ".json")).read_text())
            digest = sha(path)
            require(
                digest == info["sha256"] == info["drive_readback"]
                and info["remote_verified"]
                and info["local_verified"],
                f"unverified intervention packet {name}",
            )
            archive[name] = digest
            with zipfile.ZipFile(path) as z:
                manifest = dict(
                    (k, d)
                    for d, k in (
                        line.split("  ") for line in z.read("HASHES.sha256").decode().splitlines()
                    )
                )

                require(len(z.namelist()) == len(set(z.namelist())), "duplicate archive member")
                record = verified_member(z, manifest, "result.json")
                require(
                    record["unmodified"]
                    and record["section"] == "closed"
                    and record["identity"]["model"] == mod
                    and record["tf32"] is False
                    and record["cell"] == cell,
                    "different model or world",
                )
                episodes = verified_member(z, manifest, "episodes.json")
            idx = {}
            require(len(episodes) == 896, "incomplete mechanism panel")
            for row in episodes:
                if row["scenario"] != "occlusion":
                    continue
                require(row["world"] == world and row["motion"] == motion, "unpaired cell")
                seed = row["episode_seed"]
                require(
                    1_230_153_500 + 100 * cell <= seed < 1_230_153_500 + 100 * cell + 64,
                    "unexpected mechanism seed",
                )
                j = idx.setdefault(seed, {})
                require(row["arm"] not in j, "repeated intervention")
                y = row["outcome"]
                require(
                    y in CONTACT | {"success", "too_far", "other"}
                    and (y == "success") == row["success"]
                    and (y in CONTACT) == row["collision"],
                    "inconsistent terminal outcome",
                )
                j[row["arm"]] = y
            require(
                len(idx) == 64
                and all(
                    set(r) == set(V) | {"sham"} and r["intact"] == r["sham"] for r in idx.values()
                ),
                "episode count or sham mismatch",
            )
            require(
                set(idx) == matched.setdefault(cell, set(idx)), "mismatched seeds across models"
            )
            rows = list(idx.values())
            details[world + "-" + motion] = panel(rows)
            groups[world] += rows
        for world in groups:
            details[world] = panel(groups[world])
        tables[mod] = details
    for mod, content in tables.items():
        for world in ("wind", "v1compat"):
            p = content[world]
            print(
                mod,
                world,
                [
                    (
                        p["events"][k]["success"],
                        p["events"][k]["contacts"],
                        p["events"][k]["too_far"],
                    )
                    for k in V[:4]
                ],
                p["oracle"],
                [p["events"]["v20"][k] for k in ("gained", "lost")],
                flush=True,
            )
    return dict(source=root.name, sha256=archive, mask_order=list(V[:4]), rows=tables)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    args = a.parse_args()
    data = run(args.root)
    with args.out.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
