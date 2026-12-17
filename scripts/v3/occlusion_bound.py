"""Offline Wave 2 prefix bound. No policy, training data or single-episode export.

If the first t decisions and all resulting physics are held fixed, success requires
no contact and at most 240 misses in that prefix. Even perfect tracking on every
remaining step cannot repair either violation. The first contact or 241st miss,
whichever happens earlier, is therefore the *last* decision that can be changed
to avert that specific failure. This necessary condition grants an unconstrained
continuation and says nothing about whether any real controller can attain it.
"""

import argparse
import hashlib
import io
import itertools
import json
import math
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from scripts.v3.circuit_io import write_file

# This is a retrospective analysis of one immutable batch. Do not use a live
# model, mutable Git reference, unverified pickle or subsequent selection data.
PROOF = "89e1b2758c1a7853731994ab526594c7b9067eed921fa3752f634efaacdb9846"
REVISION = "8c6d7291eae997f35c88735be60bb6692c96fb3e"
ARMS = ("vo2", "a3", "conflict", "bias", "brake", "kl60")
MOTIONS = ("curved", "wander")
SCENARIOS = ("normal", "occlusion", "noise", "conflict")
PANELS = tuple(
    (offset, world)
    for offset in (1000, 25000, 47000, 89600)
    for world in ("wind", "v1compat")
    if (offset, world) != (25000, "v1compat")
)
CONTACTS = ("none", "target", "wall", "both")
STEPS, BUDGET = 1200, 240
ENTRY, VISIBLE = 160, 760
CUTS = (0, ENTRY, 260, 360, 460, 560, 660, 700, 720, 740, VISIBLE, STEPS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def first_block(tracked, collision):
    """Single live trajectory. Return 1200 for success. Contact wins ties."""
    if (
        tracked.ndim != 1
        or tracked.dtype != np.bool_
        or not 1 <= len(tracked) <= STEPS
        or (not collision and len(tracked) != STEPS)
    ):
        raise ValueError("invalid first-episode trace")
    misses = np.flatnonzero(~tracked)
    expiry = int(misses[BUDGET]) if len(misses) > BUDGET else STEPS
    contact = len(tracked) - 1 if collision else STEPS
    if contact < STEPS and contact <= expiry:
        return contact, "contact"
    if expiry < STEPS:
        return expiry, "miss"
    return STEPS, "success"


def prefix_curve(rows, goal):
    """Count prefixes where neither absorbing failure has occurred yet."""
    require(0 < goal <= len(rows), "invalid count goal")

    # An irreversible event at decision q has no effect until prefix length q+1.
    def count(kind):
        bins = [r["q"] for r in rows if r["cause"] == kind]
        return np.r_[0, np.cumsum(np.bincount(bins, minlength=STEPS))]

    c = count("contact")
    m = count("miss")
    u = len(rows) - c - m
    success = sum(r["outcome"] == "success" for r in rows)
    require(len(u) == STEPS + 1 and u[-1] == success, "incorrect endpoint")
    latest = int(np.flatnonzero(u >= goal)[-1])
    return dict(
        n=len(rows),
        observed_success=success,
        necessary_count=goal,
        last_prefix_meeting_count=latest,
        cuts={
            str(t): dict(
                upper=int(u[t]),
                first_contact=int(c[t]),
                first_miss_241=int(m[t]),
                contacts_any_order=sum(r["contact"] < t for r in rows),
                eligible_outcomes=dict(Counter(r["outcome"] for r in rows if r["q"] >= t)),
            )
            for t in CUTS
        },
        upper=u.tolist(),
        first_contact=c.tolist(),
        first_miss_241=m.tolist(),
    )


def oracle(policies):
    """Count overlap. Each entire recorded episode must come from one model."""
    require(len(policies) >= 2, "two or more policies required")
    space = set(next(iter(policies.values())))
    require(space and all(s.keys() == space for s in policies.values()), "unpaired scenarios")
    wins = {k: {i for i, r in v.items() if r["outcome"] == "success"} for k, v in policies.items()}
    any_win = set.union(*wins.values())
    pairs = {}
    for a, b in itertools.combinations(wins, 2):
        first, second = wins[a], wins[b]
        pairs[a + "+" + b] = dict(
            either=len(first | second),
            both=len(first & second),
            only_first=len(first - second),
            only_second=len(second - first),
            first_losses=dict(Counter(policies[a][i]["outcome"] for i in second - first)),
            second_losses=dict(Counter(policies[b][i]["outcome"] for i in first - second)),
        )
    return dict(
        n=len(space),
        any_success=len(any_win),
        none_success=len(space - any_win),
        success_histogram=dict(Counter(sum(i in s for s in wins.values()) for i in space)),
        pairs=pairs,
        subsets={
            "+".join(group): len(set.union(*(wins[m] for m in group)))
            for size in range(3, len(wins))
            for group in itertools.combinations(wins, size)
        },
        outcomes_when_all_fail={
            m: dict(Counter(rows[k]["outcome"] for k in space - any_win))
            for m, rows in policies.items()
        },
    )


def entry_by_outcome(rows):
    """Reported geometry is pre-action. Later snapshots only count survivors."""
    stats = {}
    for label in ("success", "collision", "too_far", "other_miss"):
        group = [
            r for r in rows if ("collision" if r["contact"] < STEPS else r["outcome"]) == label
        ]
        live = [r["entry"] for r in group if r["entry"] is not None]
        columns = {k for r in live for k in r}
        result = dict(episodes=len(group), alive=len(live))
        for k in sorted(columns):
            values = [r[k] for r in live if k in r]
            result[k] = dict(n=len(values), median=float(np.median(values)))
        result["missed_before_entry"] = sum(r["miss_count"] > 0 for r in live)
        result["strong_at_entry"] = sum(r["odor_mean"] >= 0.2 for r in live)
        result["odor_detected_at_entry"] = sum(r["odor_max"] > 1e-3 for r in live)
        stats[label] = result
    return stats


def sha(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def checked_zip(path, digest):
    require(path.is_file() and not path.is_symlink(), "missing or linked archive")
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"bad {path.name} digest")
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            yield z


def members(archive, index):
    names = archive.namelist()
    lines = archive.read(index).decode().splitlines()
    hashes = {name: digest for digest, name in (line.split("  ", 1) for line in lines)}
    require(
        len(names) == len(set(names)) == len(hashes) + 1 == len(lines) + 1
        and set(names) == set(hashes) | {index}
        and all(not Path(k).is_absolute() and ".." not in Path(k).parts for k in names),
        "ambiguous or incomplete hash inventory",
    )
    return hashes


def verified(archive, hashes, key):
    payload = archive.read(key)
    require(sha(payload) == hashes[key], f"member digest mismatch: {key}")
    return payload


def proof(root):
    with checked_zip(root / "verification.zip", PROOF) as z:
        hashes = members(z, "EVIDENCE.sha256")
        for key in hashes:
            verified(z, hashes, key)
        raw = json.loads(z.read("logs/drive-raw.json"))
        exports = json.loads(z.read("results/comparisons.json"))["models"]
        require(z.read("revision").decode().strip() == REVISION, "different evaluation version")
        evidence = {}
        for arm in ARMS:
            model = f"results/{arm}/model.json"
            name = f"raw/{arm}-eval.zip"
            receipt = json.loads(z.read("receipts/" + name + ".json"))
            m = json.loads(z.read(model))
            require(
                receipt == raw[name]
                and receipt["sha256"]
                == receipt["remote_sha256"]
                == receipt["drive_readback"]
                == m["archive"]
                and receipt["validation"]["arm"] == m["arm"] == arm
                and receipt["validation"]["checkpoint"] == m["checkpoint"]
                and m["revision"] == REVISION
                and exports[arm] == hashes[model],
                f"inconsistent provenance for {arm}",
            )
            evidence[arm] = (receipt, m)
    return evidence


def check_trace(t, rows):
    n = len(rows)
    for k in ("tracked", "live", "end", "contact", "collision", "d", "bearing"):
        require(t[k].shape == (n, STEPS), "bad panel dimensions")
    for k in ("tracked", "live", "end", "collision"):
        require(t[k].dtype == np.bool_, f"expected boolean {k}")
    lengths = np.array([r["steps"] for r in rows])
    require(
        lengths.dtype.kind in "iu" and ((lengths > 0) & (lengths <= STEPS)).all(),
        "invalid episode lengths",
    )
    ticks = np.arange(STEPS) + 1
    terminal = ticks == lengths[:, None]
    require(
        np.array_equal(t["live"], ticks <= lengths[:, None])
        and np.array_equal(t["end"], terminal)
        and not (t["tracked"] & ~t["live"]).any()
        and not (t["collision"] & ~terminal).any()
        and np.array_equal(t["collision"], t["contact"] > 0)
        and t["contact"].dtype.kind in "iu"
        and np.isin(t["contact"], np.arange(len(CONTACTS))).all(),
        "inconsistent live, terminal or contact trace",
    )
    require(
        t["applied"].shape == (n, STEPS, 2)
        and t["valid"].shape == (n, STEPS, 4)
        and t["odor"].shape == (n, STEPS, 2)
        and all(np.isfinite(t[k]).all() for k in ("d", "bearing", "applied", "odor")),
        "invalid entry measurements",
    )


def episode(t, j, r, ref):
    n = r["steps"]
    hits = t["tracked"][j, :n]
    q, cause = first_block(hits, r["collision"])
    contact = CONTACTS[t["contact"][j, n - 1]]
    require(
        r["contact"] == contact
        and (contact != "none") is r["collision"]
        and (cause == "success") is r["success"]
        and abs(hits.sum() / n - r["tracking_fraction"]) < 1e-6
        and ref["steps"] == n
        and ref["collision"] == r["collision"]
        and round(ref["tracking_1200"] * STEPS) == hits.sum(),
        "trajectory and endpoint disagree",
    )
    # Within-distance is the official post-physics float64 score. Do not
    # reconstruct it from the pre-action float32 d observations.
    near = round(n * r["within_distance_fraction"])
    require(hits.sum() <= near <= n, "invalid tracked/near counts")
    if contact != "none":
        outcome = contact
    elif cause == "success":
        outcome = "success"
    else:
        outcome = "too_far" if n - near > BUDGET else "other_miss"
    require(outcome == ref["outcome"], "wrong outcome")
    if r["scenario"] != "occlusion":
        return None
    require(
        round(ref["tracking_600"] * 600) == hits[ENTRY:VISIBLE].sum()
        and round(r["fixed_window_tracking"] * 600) == hits[ENTRY - 1 : VISIBLE - 1].sum(),
        "mixed action and recorder windows",
    )
    entry = None
    if n > ENTRY:
        require(t["valid"][j, ENTRY, 2] == 1, "missing odor at occlusion entry")
        entry = dict(
            miss_count=int(ENTRY - hits[:ENTRY].sum()),
            distance_m=float(t["d"][j, ENTRY]),
            previous_m_s=float(t["applied"][j, ENTRY - 1, 0]),
            odor_max=float(t["odor"][j, ENTRY].max()),
            odor_mean=float(t["odor"][j, ENTRY].astype(float).mean()),
        )
        for step in (ENTRY, 180, 200, 240, 320):
            if step < n:
                entry[f"abs_bearing_deg_t{step}"] = math.degrees(abs(t["bearing"][j, step]))
    return dict(
        q=q, cause=cause, outcome=outcome, contact=n - 1 if r["collision"] else STEPS, entry=entry
    )


def cell(z, hashes, summary, model, panel, motion):
    offset, world = panel
    key = f"{offset}-{world}-{motion}"
    data = {
        name: verified(z, hashes, f"{key}/{name}")
        for name in ("manifest.json", "episodes.jsonl", "trace.pt", "odor.npy")
    }
    meta = json.loads(data["manifest.json"])
    require(
        summary["cells"][key]
        == dict(manifest=sha(data["manifest.json"]), odor=sha(data["odor.npy"]), rows=256)
        and meta["world_version"] == "v3-world-1"
        and meta["frozen_version"] == "v3-frozen-2"
        and meta["revision"] == REVISION
        and meta["seed"] == 1
        and (meta["offset"], meta["world"], meta["motion"]) == (offset, world, motion)
        and meta["dynamics"] == model["dynamics"]
        and meta["episodes"] == sha(data["episodes.jsonl"])
        and meta["trace"] == sha(data["trace.pt"]),
        f"wrong manifest for {key}",
    )
    rows = [json.loads(x) for x in data["episodes.jsonl"].splitlines()]
    expected = {(s, 1220100000 + offset + i) for s in SCENARIOS for i in range(64)}
    require(
        len(rows) == len(expected)
        and {(r["scenario"], r["episode_seed"]) for r in rows} == expected
        and all(
            r["commit"] == REVISION
            and r["artifact_sha256"] == meta["dynamics"]
            and r["world"] == world
            and r["motion"] == motion
            and r["train_seed"] == 1
            for r in rows
        ),
        f"missing, duplicate or mismatched scene in {key}",
    )
    original = [
        r for r in model["episodes"][str(offset)] if r["world"] == world and r["motion"] == motion
    ]
    refs = {(r["scenario"], r["seed"]): r for r in original}
    require(
        len(original) == len(expected) and set(refs) == expected,
        f"wrong sealed reference for {key}",
    )
    arrays = torch.load(io.BytesIO(data["trace.pt"]), map_location="cpu", weights_only=True)
    t = {k: v.numpy() for k, v in arrays.items()}
    t["odor"] = np.load(io.BytesIO(data["odor.npy"]), allow_pickle=False)
    check_trace(t, rows)
    records = {}
    for j, r in enumerate(rows):
        item = episode(t, j, r, refs[r["scenario"], r["episode_seed"]])
        if item is not None:
            records[motion, r["episode_seed"]] = item
    return records


def arm_rows(root, arm, receipt, model):
    path = root / "raw" / f"{arm}-eval.zip"
    require(path.stat().st_size == receipt["bytes"], "incorrect packet size")
    with checked_zip(path, receipt["sha256"]) as z:
        hashes = members(z, "HASHES.sha256")
        require(hashes == receipt["inner"], "changed member ledger")
        summary = json.loads(verified(z, hashes, "summary.json"))
        cells = {f"{o}-{w}-{m}" for o, w in PANELS for m in MOTIONS}
        require(
            set(summary["cells"]) == cells
            and summary["arm"] == arm
            and summary["revision"] == REVISION
            and summary["tf32"] is False
            and summary["checkpoint"] == model["checkpoint"],
            "incorrect evaluation summary",
        )
        for name in hashes:
            if name.split("/")[0] not in cells and name != "summary.json":
                verified(z, hashes, name)
        return {
            panel: {
                k: r
                for motion in MOTIONS
                for k, r in cell(z, hashes, summary, model, panel, motion).items()
            }
            for panel in PANELS
        }


def report(root):
    evidence = proof(root)
    data = {}
    for arm, (receipt, model) in evidence.items():
        data[arm] = arm_rows(root, arm, receipt, model)
        print("Verified", arm, flush=True)
    panels = {}
    for panel in PANELS:
        policies = {m: data[m][panel] for m in ARMS}
        groups = {}
        for motion, goal in (("pooled", 35), ("curved", 12), ("wander", 10)):
            subset = {
                m: {k: r for k, r in rows.items() if motion == "pooled" or k[0] == motion}
                for m, rows in policies.items()
            }
            groups[motion] = dict(
                oracle=oracle(subset),
                arms={
                    m: dict(
                        **prefix_curve(list(rows.values()), goal),
                        entry=entry_by_outcome(rows.values()),
                    )
                    for m, rows in subset.items()
                },
            )
        offset, world = panel
        panels[f"{offset}-{world}"] = groups
    checked = sum(len(p) for groups in data.values() for p in groups.values())
    require(checked == len(ARMS) * len(PANELS) * len(MOTIONS) * 64, "incomplete block")
    return dict(
        schema=1,
        scope="Retrospective single-seed development, no policy selection or deployment.",
        time="t unchanged transitions, zero-based first free decision t, dt=0.05 s.",
        criterion="No contact and at most 240 untracked steps out of 1200.",
        curves="Index 0..1200. Upper = n - first_contact - first_miss_241. Contact wins ties.",
        goals="Only Wind 1000 has the original 35/12/10 count gates. Others are descriptive.",
        oracle="Union of whole-episode wins using hindsight. Not an attainable policy guarantee.",
        entry="Pre-action t=160. Later bearing snapshots exclude terminated runs.",
        odor="Raw bilateral mean >=0.2 (strong), maximum >0.001 (detected). No wall mask.",
        panels_checked=len(ARMS) * len(PANELS) * len(MOTIONS),
        occlusion_episodes=checked,
        revision=REVISION,
        proof_sha256=PROOF,
        archive_sha256={m: x[0]["sha256"] for m, x in evidence.items()},
        verified_episodes=checked * len(SCENARIOS),
        panels=panels,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Sealed Wave 2 batch")
    parser.add_argument("--out", required=True, type=Path, help="New aggregate JSON")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("output must be a new file")
    torch.set_num_threads(1)
    blob = (
        json.dumps(report(args.root), sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    print("SHA256", write_file(args.out, lambda stream: stream.write(blob)))
