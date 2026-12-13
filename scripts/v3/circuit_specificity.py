"""Paired contrasts on the intervention clock, with a visible control.

These development intervals resample matched episodes within a trained
model. Graph controls are averaged within each episode and never pooled
as additional episodes, runs or training seeds.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from flytrack_core.contracts import file_sha256
from flytrack_v3.world import WORLD_VERSION

from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV

SEEDS = (3901, 3902, 3903)
LESIONS = ("silence/PFL3", "feedback/PFNa")
WINDOW = (160, 760)


def matched(lesion):
    return [f"matched_{lesion}/{seed}" for seed in SEEDS]


def _verify_controls(descriptions):
    """Check physical membership even when three distinct seed labels were supplied."""
    for lesion in LESIONS:
        field = "cells" if lesion.startswith("silence/") else "slots"
        sets = []
        for key in (lesion, *matched(lesion)):
            desc = descriptions.get(key, {})
            ids = desc.get(field)
            if (
                not isinstance(ids, list)
                or not ids
                or any(type(i) is not int for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError(f"missing or malformed control membership for {key}")
            sets.append(frozenset(ids))
            if field == "slots":
                loop = desc.get("loop", {})
                if (
                    loop.get("selected_seeds") != list(SEEDS)
                    or loop.get("distinct_controls") != len(SEEDS)
                    or loop.get("missing_controls") != 0
                    or loop.get("repeated_controls") != 0
                ):
                    raise ValueError("incomplete feedback controls")
        target, *controls = sets
        if len(set(controls)) != len(SEEDS) or any(
            len(ids) != len(target) or target & ids for ids in controls
        ):
            raise ValueError("expected three distinct controls disjoint from the target")


def verify_rows(rows, meta):
    n = meta["n"]
    expected = range(meta["first_episode"], meta["first_episode"] + n)
    keys = ["intact", "sham", *[key for x in LESIONS for key in (x, *matched(x))]]
    if (
        n < 1
        or len(rows) != len(keys) * n
        or set(keys) != set(meta["effects"])
        or meta["split"] != "mechanism"
        or meta.get("world_version") != WORLD_VERSION
        or meta["protocol"] != file_sha256(DEV)
        or tuple(meta["window_steps"]) != WINDOW
        or not 0 <= meta["onset_max_distance_m"] <= 0.01
    ):
        raise ValueError("unexpected pairing or window")
    _verify_controls(meta.get("interventions", {}))
    arms = {k: {} for k in keys}
    for row in rows:
        k = row["intervention"]
        seed = row["episode_seed"]
        hits = row["intervention_tracked"]
        if (
            k not in arms
            or seed not in expected
            or seed in arms[k]
            or row["scenario"] != meta["scenario"]
            or row["train_seed"] != meta["seed"]
            or row["world"] != meta["world"]
            or row["motion"] != meta["motion"]
            or row["artifact_sha256"] != meta["dynamics"]
            or row["commit"] != meta["revision"]
            or not isinstance(hits, int)
            or not 0 <= hits <= 600
            or row["intervention_fraction"] != hits / 600
            or (not row["live_at_onset"] and hits != 0)
        ):
            raise ValueError("unmatched episode")
        arms[k][seed] = row
    result = {}
    for k, group in arms.items():
        values = np.array([group[i]["intervention_fraction"] for i in expected])
        if (
            len(group) != n
            or abs(values.mean() - meta["effects"][k]["intervention_fraction"]) > 1e-12
            or any(
                group[i]["live_at_onset"] != arms["intact"][i]["live_at_onset"] for i in expected
            )
        ):
            raise ValueError("inconsistent intervention summary")
        result[k] = values
    if not np.array_equal(result["intact"], result["sham"]):
        raise ValueError("invalid sham")
    return result


def read_arms(archive):
    with zipfile.ZipFile(archive) as z:
        (folder,) = [
            p.removesuffix("manifest.json") for p in z.namelist() if p.endswith("/manifest.json")
        ]
        meta = json.loads(z.read(folder + "manifest.json"))
        body = z.read(folder + "episodes.jsonl")
    if hashlib.sha256(body).hexdigest() != meta["episodes"]:
        raise ValueError("episode digest mismatch")
    return verify_rows([json.loads(r) for r in body.splitlines()], meta), meta


def summarize(hidden, visible, boot):
    def describe(x):
        lo, hi = np.quantile(x[boot].mean(1), [0.025, 0.975])
        return dict(
            mean=float(x.mean()),
            interval=[float(lo), float(hi)],
            worse=int((x < 0).sum()),
            better=int((x > 0).sum()),
        )

    result = {}
    for k in LESIONS:
        controls = matched(k)
        delta = []
        for data in (hidden, visible):
            # Compare integer frame counts before dividing. Even three identical
            # fractions can produce a tiny nonzero residual after floating averaging.
            frames = np.rint(600 * data[k]).astype(np.int64)
            others = np.rint(600 * np.stack([data[m] for m in controls])).astype(np.int64)
            delta.append((len(controls) * frames - others.sum(0)) / (600 * len(controls)))
        result[k] = dict(
            occlusion=describe(delta[0]),
            normal=describe(delta[1]),
            difference=describe(delta[0] - delta[1]),
            intact_occlusion=describe(hidden[k] - hidden["intact"]),
            intact_normal=describe(visible[k] - visible["intact"]),
            by_control={
                m: dict(
                    occlusion=float((hidden[k] - hidden[m]).mean()),
                    normal=float((visible[k] - visible[m]).mean()),
                )
                for m in controls
            },
        )
    return result


def compare(occlusion, normal):
    hidden, h = read_arms(occlusion)
    visible, v = read_arms(normal)
    fields = (
        "seed",
        "dynamics",
        "parent",
        "frozen",
        "world",
        "motion",
        "protocol",
        "revision",
        "first_episode",
        "n",
        "summation",
        "interventions",
    )
    if (
        h["scenario"] != "occlusion"
        or v["scenario"] != "normal"
        or any(h[k] != v[k] for k in fields)
    ):
        raise ValueError("control differs from intervention")
    n = h["n"]
    rng = np.random.default_rng(3904)
    ids = rng.integers(0, n, size=(20_000, n))
    return dict(
        n=n,
        training_seed=h["seed"],
        world_version=WORLD_VERSION,
        world=h["world"],
        motion=h["motion"],
        samples=20000,
        bootstrap_seed=3904,
        window=list(WINDOW),
        estimator="lesion minus within-episode mean of three controls, occluded minus visible",
        inference="descriptive, paired episodes within ONE model",
        files=[file_sha256(archive) for archive in (occlusion, normal)],
        summary={k: [float(hidden[k].mean()), float(visible[k].mean())] for k in hidden},
        contrasts=summarize(hidden, visible, ids),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("occlusion", "normal", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    data = compare(args.occlusion, args.normal)
    print(write_new(args.out, data))
    print(json.dumps(data))
