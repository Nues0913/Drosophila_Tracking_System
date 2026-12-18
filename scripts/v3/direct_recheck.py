"""Recount the six original gates from integer trial counts in the raw packets.

The script is independent of the training and evaluation modules. It works
on CPU without torch, the simulator, or access to any external service.
"""

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

OFFSETS = (1000, 25000, 47000, 76300, 89600, 96700, 98300, 92400)
MOTIONS = ("curved", "wander")
WORLDS = ("wind", "v1compat")
CASES = ("normal", "occlusion", "noise", "conflict")
MODELS = ("vo2", "conflict", "direct")


def design(study):
    if study == "E1":
        return MODELS, OFFSETS, 30
    if study == "E2":
        return ("vo2", "conflict", "response"), (*OFFSETS, 93700), 34
    raise ValueError("unknown study")


def require(ok, key):
    if not ok:
        raise ValueError(key)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def replay(root, name, *, study="E1"):
    models, offsets, _ = design(study)
    require(name in models, "unexpected model")
    record = json.loads((root / f"receipts/raw/{name}-eval.zip.json").read_text())
    archive = root / f"raw/{name}-eval.zip"
    require(
        record["remote_sha256"] == record["sha256"] == digest(archive)
        and record.get("drive_readback", record["sha256"]) == record["sha256"]
        and record["bytes"] == archive.stat().st_size,
        "unmatched episode packet",
    )
    rev = (root / "revision").read_text().strip()
    result = {}
    cells = {
        f"{off}-{w}-{m}"
        for off in offsets
        for w in WORLDS
        if w == "wind" or off != 25000
        for m in MOTIONS
    }
    with zipfile.ZipFile(archive) as z:
        require(len(z.namelist()) == len(set(z.namelist())), "duplicate entry")
        raw = z.read("summary.json")
        require(
            hashlib.sha256(raw).hexdigest() == record["inner"]["summary.json"], "summary mismatch"
        )
        header = json.loads(raw)
        require(
            header["arm"] == name
            and header["revision"] == rev
            and header["tf32"] is False
            and set(header["cells"]) == cells,
            "incomplete comparison",
        )
        for offset in offsets:
            for world in ("wind",) if offset == 25000 else WORLDS:
                for motion in MOTIONS:
                    block = f"{offset}-{world}-{motion}"
                    item = z.read(f"{block}/episodes.jsonl")
                    manifest = z.read(f"{block}/manifest.json")
                    require(
                        hashlib.sha256(manifest).hexdigest()
                        == record["inner"][f"{block}/manifest.json"]
                        == header["cells"][block]["manifest"]
                        and header["cells"][block]["rows"] == 256,
                        "detached cell manifest",
                    )
                    meta = json.loads(manifest)
                    require(
                        hashlib.sha256(item).hexdigest()
                        == record["inner"][f"{block}/episodes.jsonl"]
                        == meta["episodes"],
                        "cell digest",
                    )
                    require(
                        meta["n"] == 64
                        and meta["offset"] == offset
                        and meta["seed"] == 1
                        and meta["world"] == world
                        and meta["motion"] == motion
                        and meta["revision"] == rev
                        and meta["torch"] == header["torch"]
                        and meta["dynamics"] == header["inputs"]["dynamics"]
                        and meta["frozen"] == header["inputs"]["frozen"]
                        and meta["split"] == "development"
                        and meta["world_version"] == "v3-world-1"
                        and meta["frozen_version"] == "v3-frozen-2",
                        "cell configuration",
                    )
                    rows = list(map(json.loads, item.splitlines()))
                    require(len(rows) == 256, "missing rows")
                    for i, r in enumerate(rows):
                        sid = 1_220_100_000 + offset + i % 64
                        scenario = CASES[i // 64]
                        key = offset, world, motion, scenario, sid
                        require(
                            key not in result
                            and r["episode_seed"] == sid
                            and (r["world"], r["motion"], r["scenario"])
                            == (world, motion, scenario)
                            and r["commit"] == rev
                            and r["train_seed"] == 1
                            and r["artifact_sha256"] == meta["dynamics"],
                            "unpaired sample",
                        )
                        steps = r["steps"]
                        raw = r["tracking_fraction"] * steps
                        hits = round(raw)
                        distance = steps * r["within_distance_fraction"]
                        near = round(distance)
                        require(
                            type(steps) is int
                            and 0 < steps <= 1200
                            and 0 <= hits <= near <= steps
                            and abs(distance - near) < 0.0002
                            and abs(raw - hits) < 0.0002,
                            "invalid tracking counts",
                        )
                        contact = r["contact"]
                        collision = contact in ("target", "wall", "both")
                        require(
                            contact in ("target", "wall", "both", "none")
                            and collision == r["collision"]
                            and (collision or steps == 1200),
                            "failed contact rule",
                        )
                        success = steps == 1200 and hits >= 960 and not collision
                        require(success == r["success"], "success differs from first episode")
                        result[key] = (success, collision, contact, hits, near)
    require(len(result) == 256 * len(cells), "wrong number of experiments")
    return result, header


def count(panel, world=None, scenario=None, motion=None):
    selected = [
        v
        for (w, m, c, _), v in panel.items()
        if (not world or world == w)
        and (not motion or m == motion)
        and (not scenario or c == scenario or scenario == "visible" and c != "occlusion")
    ]
    returns = sum(x[0] for x in selected)
    contacts = sum(x[1] for x in selected)
    return len(selected), returns, contacts


def recount(vo, model):
    full = count(model, "wind", "occlusion")
    old = count(vo, "wind", "occlusion")
    normal = count(model, scenario="normal")
    oldnormal = count(vo, scenario="normal")
    vis = count(model, scenario="visible")
    oldvis = count(vo, scenario="visible")
    require(
        full[0] == old[0] == 128
        and normal[0] == oldnormal[0] == 256
        and vis[0] == oldvis[0] == 768,
        "denominator mismatch",
    )
    both = dict(
        success_gain=full[1] >= max(35, old[1] + 13),
        collision_reduction=full[2] <= min(41, old[2] - 20),
        pooled_normal=normal[1] >= max(243, oldnormal[1] - 5),
        pooled_non_occluded_contacts=vis[2] <= min(37, oldvis[2] + 15),
    )
    for m, low, high in (("curved", 12, 33), ("wander", 10, 28)):
        n, s, c = count(model, "wind", "occlusion", m)
        prev, a, b = count(vo, "wind", "occlusion", m)
        require(n == prev == 64, "motion denominator")
        both[m] = s >= max(low, a) and c <= min(high, b)
    keep = {
        w + "/" + k: count(model, w, k)[1] >= count(vo, w, k)[1] - 2
        for w in WORLDS
        for k in ("normal", "noise")
    }
    keep["pooled_contacts"] = vis[2] <= oldvis[2] + 15
    return both, keep


def panel(d, off):
    return {k[1:]: v for k, v in d.items() if k[0] == off}


def verify(root, decision, *, study="E1"):
    models, offsets, ncells = design(study)
    require(
        decision["revision"] == (root / "revision").read_text().strip()
        and decision["holdout"] == offsets[-1],
        "wrong trial identity",
    )
    values = {}
    controls = []
    for k in models:
        values[k], h = replay(root, k, study=study)
        receipt = json.loads((root / f"receipts/raw/{k}-eval.zip.json").read_text())
        controls.append((h["device"], h["torch"], h["inputs"]["frozen"], receipt["session"]))
        require(len(values[k]) == 256 * ncells, "wrong episode count")
    require(len(set(controls)) == 1, "unmatched operator or hardware")
    require(all(d.keys() == values["vo2"].keys() for d in values.values()), "nonidentical roster")
    results = {}
    for name in models[1:]:
        gates, retention = recount(panel(values["vo2"], 1000), panel(values[name], 1000))
        ref = decision["results"][name]
        require(
            ref["six"] == gates
            and ref["retention"]["checks"] == retention
            and ref["passed"] == all(gates.values())
            and ref["retention"]["eligible"] == all(retention.values()),
            "criteria mismatch",
        )
        results[name] = dict(six=gates, retention=retention)
    allrows = {}
    for off in offsets:
        allrows[off] = {}
        for world in ("wind",) if off == 25000 else WORLDS:
            sample = {
                key: {
                    k: v for k, v in panel(m, off).items() if k[0] == world and k[2] == "occlusion"
                }
                for key, m in values.items()
            }
            first = sample["conflict"]
            hidden = {}
            for name, d in sample.items():
                require(len(d) == 128, "wrong size by motion")
                n, s, c = count(d)
                contacts = Counter(v[2] for v in d.values())
                gained = sum(v[0] and not first[k][0] for k, v in d.items())
                lost = sum(not v[0] and first[k][0] for k, v in d.items())
                require(gained - lost == s - count(first)[1], "difference identity")
                hidden[name] = dict(
                    n=n,
                    success=s,
                    collision=c,
                    target=contacts["target"],
                    wall=contacts["wall"],
                    both=contacts["both"],
                    gained=gained,
                    lost=lost,
                    total_hits=sum(v[3] for v in d.values()),
                )
                if name == models[-1]:
                    q = decision["results"][name]["transitions"]["conflict"][str(off)][world]
                    require(
                        q["gained"] == gained and q["lost"] == lost, "lost or gained disagreement"
                    )
            allrows[off][world] = hidden
    fresh = allrows[offsets[-1]]["wind"]
    better = (
        fresh[models[-1]]["success"] > fresh["conflict"]["success"]
        and fresh[models[-1]]["collision"] <= fresh["conflict"]["collision"]
    )
    direct = results[models[-1]]
    proposal = (
        models[-1]
        if better and all(direct["six"].values()) and all(direct["retention"].values())
        else None
    )
    require(
        proposal == decision["proposal"]
        and better == decision["results"][models[-1]]["replicated"]
        and not decision["eligible_for_deployment"],
        "unverified recommendation",
    )
    return dict(
        episodes=256 * 3 * ncells,
        cells=3 * ncells,
        checks=results,
        proposal=proposal,
        independent=better,
        tables=allrows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("decision", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--study", choices=("E1", "E2"), default="E1")
    args = cli.parse_args()
    proof = verify(args.root, json.loads(args.decision.read_text()), study=args.study)
    with args.output.open("x") as f:
        json.dump(proof, f, indent=2, sort_keys=True)
    print("VERIFIED", proof["episodes"], proof["cells"], proof["proposal"])
