"""Replay one original selection cell after a worker replacement, outside the study.

Do not pass replay data back to Study.choose or to any formal score calculation.
"""

from __future__ import annotations

import argparse
import inspect
import math
from pathlib import Path

from flytrack_v3.train import sha256

from scripts.v3.provenance import Evidence, checkpoint_path
from scripts.v3.recalculate import check_file, read_cell
from scripts.v3.registry import write_new
from scripts.v3.training_review import training_pair

REFERENCE = "selection/VO3/s1/v1compat-curved"
DISCRETE = (
    "run_id",
    "variant",
    "commit",
    "artifact_sha256",
    "stage",
    "analysis",
    "noise_scale",
    "train_seed",
    "world",
    "scenario",
    "motion",
    "episode_seed",
    "success",
    "collision",
    "contact",
    "contact_phase",
    "steps",
    "tracking_fraction",
    "tracked_bits",
)


def with_replay(db, plan):
    """A sealed recovery normally omits the unselected head. Retain both for this one cell."""
    source = db.require(REFERENCE, "episodes.jsonl", "manifest.json")
    units, checks = plan["units"].copy(), plan["checkpoints"].copy()
    for n in (1, 2):
        key = f"fit-VO3-s1-stage{n}"
        folder, receipt = db.check(key)
        progress = receipt["progress"]
        if (progress["variant"], progress["seed"], progress["stage"]) != ("VO3", 1, n):
            raise ValueError("incorrect replay checkpoint")
        dest = checkpoint_path(folder, progress)
        if checks.setdefault(dest, progress["checkpoint"]) != progress["checkpoint"]:
            raise ValueError("different recovery checkpoint")
        units.setdefault(key, False)
    return dict(
        plan, units=units, checkpoints=checks, replay_reference=sha256(source / "episodes.jsonl")
    )


def replay_worker(study_name, job, expected):
    """Run from the frozen worker checkout, in the same environment as the transfer job."""
    raise RuntimeError("R1 is permanently withdrawn. The R4 external GRU is ineligible.")
    from pathlib import Path

    import torch

    from scripts.v3.registry import sha256
    from scripts.v3.selection import paired_selection
    from scripts.v3.study import Study, validate_stage

    torch.set_num_threads(1)
    study = Study(
        Path("/content") / study_name,
        Path("/content/flytrack-r3/models"),
        Path("/content/src-legacy1"),
        expected,
    )
    parent = study.parent("VO3", 1)
    heads = []
    for n in (1, 2):
        folder = study.stage_folder("VO3", 1, n)
        validate_stage(folder, study.cfg, expected, "VO3", 1, n, sha256(parent / "SHA256SUMS"))
        heads.append(folder / "head")
    out = Path("/content") / f"replay-{job}"
    if out.exists():
        raise FileExistsError(out)
    paired_selection(parent, heads, "VO3", 1, "v1compat", "curved", out, expected)
    print("REPLAY", out, sha256(out / "episodes.jsonl"), sha256(out / "manifest.json"), flush=True)


def write_script(path, study_name, job, expected):
    inputs = study_name, job, expected
    with path.open("x") as f:
        f.write(inspect.getsource(replay_worker) + f"\nreplay_worker(*{inputs!r})\n")
    return sha256(path)


def differences(a, b):
    if not a or len(a) != len(b):
        raise ValueError("incomplete replay")
    keys = set().union(*(r.keys() for r in a))
    if not set(DISCRETE) <= keys:
        raise ValueError("missing identity or outcome")
    counts = dict.fromkeys(sorted(keys), 0)
    maxima = {}
    onset = []
    for x, y in zip(a, b, strict=True):
        if x.keys() != y.keys() or not set(DISCRETE) <= x.keys():
            raise ValueError("different replay schema")
        for key, left in x.items():
            right = y[key]
            if left != right:
                counts[key] += 1
                if type(left) in (int, float) and type(right) in (int, float):
                    maxima[key] = max(maxima.get(key, 0), abs(left - right))
        if x.get("onset_xy") is not None and y.get("onset_xy") is not None:
            onset.append(math.dist(x["onset_xy"], y["onset_xy"]))
    return dict(
        rows=len(a),
        differing_rows=counts,
        max_abs=maxima,
        max_onset_difference_m=max(onset, default=None),
        onset_pairs=len(onset),
        same_identity_outcomes_tracking=all(counts[k] == 0 for k in DISCRETE),
    )


def compare(root, expected, observed):
    db = Evidence(root, expected)
    if observed.resolve().is_relative_to(root.resolve()):
        raise ValueError("replay must remain outside the study")
    heads = training_pair(db, "VO3", 1)["models"]
    params = ("VO3", 1, "v1compat", "curved", heads, "selection")
    a, src = check_file(db, *params)
    b, dst = read_cell(observed, db.cfg, db.expected, *params)
    return dict(
        protocol=expected,
        reference=REFERENCE,
        sha256=[src["episodes"], dst["episodes"]],
        seconds=[src["seconds"], dst["seconds"]],
        byte_match=src["episodes"] == dst["episodes"],
        **differences(a, b),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expected", required=True)
    for name in ("root", "observed", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    report = compare(args.root, args.expected, args.observed)
    write_new(args.output, report)
    stable = report["same_identity_outcomes_tracking"]
    print(
        "RECHECK",
        sha256(args.output),
        report["rows"],
        "bytes",
        report["byte_match"],
        "outcomes",
        stable,
    )
    raise SystemExit(0 if stable else 1)
