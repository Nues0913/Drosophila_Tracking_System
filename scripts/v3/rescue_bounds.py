"""Counterfactual deadlines given an unchanged physical prefix.

This is deliberately downstream of scoring. The empirical guarantee uses
only recorded tracking and terminal flags. The optional reachability bound
assumes ideal forward-only motion with the stated numerical guards.
"""

import argparse
import io
import json
import math
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256

from scripts.v3.occlusion_bound import (
    BUDGET,
    MOTIONS,
    STEPS,
    check_trace,
    checked_zip,
    members,
    proof,
    require,
    verified,
)

GOALS = {"curved": 12, "wander": 10, "pooled": 35}
DT = 0.05
DISTANCE_GUARD = 0.0001
ANGLE_GUARD = 0.001


def cumulative_limit(previous, n, accel, maximum):
    """Sum the largest possible absolute command with actuator slew.

    The per-step increment includes one microunit of upward slack. A stop
    that overrides the slew cannot increase the absolute envelope.
    """
    x = np.minimum(np.abs(previous), maximum)
    inc = accel * DT + 1e-6
    m = np.minimum(np.floor((maximum - x) / inc), n)
    return DT * (x * m + inc * m * (m + 1) / 2 + maximum * (n - m))


def unavoidable(d, b, previous, k):
    """Every one of the next k frames must miss, even granting full information."""
    d = np.maximum(0, d - DISTANCE_GUARD)
    b = np.clip(np.abs(b) - ANGLE_GUARD, 0, math.pi)
    advance = cumulative_limit(previous[..., 0], k, 1.0, 0.5)
    rotation = cumulative_limit(previous[..., 1], k, 3.0, 1.5) + ANGLE_GUARD
    target = 0.20 * DT * k + DISTANCE_GUARD
    # Bound the component of any possible forward motion along the
    # original sight line. Even the best heading cannot beat this.
    projected = advance * np.maximum(0, np.cos(np.maximum(0, b - rotation)))
    far = d - target - projected > 2.0
    # Under successful tracking, agent travel plus the last sight-line
    # vector lie in a common cone of width at most rotation + pi/4.
    # If the cone width is >= pi, the angle test is vacuous.
    ray = np.where(d > target, np.arcsin(np.clip(target / np.maximum(d, 1e-8), 0.0, 1.0)), math.pi)
    off = b - rotation - ray > math.pi / 4
    return far | off


def limits(t, rows):
    """Prefix t excludes the t'th decision. Contact always kills success."""
    selected = np.array([r["scenario"] == "occlusion" for r in rows])
    require(selected.shape == (256,) and selected.sum() == 64, "bad scenario array")
    missed = np.cumsum(~t["tracked"][selected], axis=1, dtype=np.int64)
    contact = np.cumsum(t["collision"][selected], axis=1, dtype=np.int64)
    exact = np.column_stack((np.ones(64, dtype=bool), (contact == 0) & (missed <= BUDGET)))
    success = np.array([r["success"] for r in rows])[selected]
    require(np.array_equal(success, exact[:, -1]), "scored and inferred endpoints differ")

    # At most 240 misses. Among the next 241 - m steps there must be a
    # tracked step, unless fewer remain and all could be missed legally.
    budget = BUDGET + 1 - np.column_stack((np.zeros(64, dtype=np.int64), missed[:, :-1]))
    k = np.maximum(0, np.minimum(budget, STEPS - np.arange(STEPS)[None, :]))
    applied = t["applied"][selected].astype(np.float64)
    require(
        (applied[..., 0] >= 0).all()
        and (applied[..., 0] <= 0.5).all()
        and (np.abs(applied[..., 1]) <= 1.5).all(),
        "actuator limits changed",
    )
    previous = np.pad(applied[:, :-1], ((0, 0), (1, 0), (0, 0)))
    previous[:, 0] = [0.5, 1.5]
    impossible = unavoidable(
        t["d"][selected].astype(float), t["bearing"][selected].astype(float), previous, k
    )
    relaxed = exact.copy()
    relaxed[:, :-1] &= ~((budget == k) & impossible)
    # A longer immutable prefix retains every earlier impossibility.
    relaxed = np.logical_and.accumulate(relaxed, axis=1)
    require(np.array_equal(relaxed[:, -1], success), "physical bound excludes a recorded success")
    return np.stack((exact.sum(axis=0), relaxed.sum(axis=0)))


def deadlines(curve, goal, lost):
    """Conditional on losing exactly lost successes of the original policy."""
    curve = np.asarray(curve)
    require(
        curve.ndim == 1
        and len(curve) == STEPS + 1
        and (curve >= 0).all()
        and (np.diff(curve) <= 0).all(),
        "not an upper envelope",
    )
    require(0 < goal <= curve[0] and 0 <= lost <= curve[-1], "invalid goal or lost count")
    # successes retained = s - lost. To attain goal, at least goal-(s-lost)
    # failures must have been rescued. At most curve[t]-s can wait until t.
    need = np.maximum(0, goal + lost - curve)
    dates = [int(np.flatnonzero(need >= i)[0]) - 1 for i in range(1, int(need[-1]) + 1)]
    return dict(
        gains=int(need[-1]),
        last_index=dates,
        before_reappearance=int(need[760]),
        before_last_five_seconds=int(need[660]),
    )


def inspect_model(root, name, receipt, model):
    path = root / "raw" / (name + "-eval.zip")
    require(
        receipt["sha256"] == receipt["remote_sha256"] == model["archive"]
        and model["arm"] == name
        and path.stat().st_size == receipt["bytes"],
        "wrong evaluation source",
    )
    curves = {}
    with checked_zip(path, receipt["sha256"]) as z:
        hashes = members(z, "HASHES.sha256")
        require(hashes == receipt["inner"], "changed evaluation members")
        for motion in MOTIONS:
            key = "1000-wind-" + motion

            def load(filename, key=key):
                return verified(z, hashes, key + "/" + filename)

            rows = [json.loads(x) for x in load("episodes.jsonl").splitlines()]
            t = {
                k: v.numpy()
                for k, v in torch.load(
                    io.BytesIO(load("trace.pt")), map_location="cpu", weights_only=True
                ).items()
            }
            t["odor"] = np.load(io.BytesIO(load("odor.npy")), allow_pickle=False)
            check_trace(t, rows)
            table = {
                (r["scenario"], r["seed"]): r
                for r in model["episodes"]["1000"]
                if r["world"] == "wind" and r["motion"] == motion
            }
            require(
                len(table)
                == len(rows)
                == len({(r["scenario"], r["episode_seed"]) for r in rows})
                == 256,
                "unmatched scenes",
            )
            for r in rows:
                ref = table[r["scenario"], r["episode_seed"]]
                require(
                    r["motion"] == motion
                    and r["world"] == "wind"
                    and r["train_seed"] == 1
                    and r["commit"] == model["revision"]
                    and r["artifact_sha256"] == model["dynamics"]
                    and r["collision"] == ref["collision"]
                    and r["steps"] == ref["steps"]
                    and r["success"] == (ref["outcome"] == "success"),
                    "mismatched endpoint",
                )
            curves[motion] = limits(t, rows)
    curves["pooled"] = sum(curves.values())
    data = {}
    for group, (pure, physics) in curves.items():
        require((pure >= physics).all(), "physical bound widened the count")

        def report(x, group=group):
            return dict(
                upper=x.tolist(),
                deadlines={
                    str(k): deadlines(x, GOALS[group], k)
                    for k in (0, 1, 2, 3, 5, 7, 10)
                    if k <= x[-1]
                },
            )

        data[group] = dict(goal=GOALS[group], exact=report(pure), ideal_motion=report(physics))
    return dict(archive=receipt["sha256"], **data)


def run(root, prior):
    torch.set_num_threads(1)
    if prior:
        sources = proof(root)
    else:
        from scripts.v3.recovery_eval import MODELS
        from scripts.v3.recovery_report import revision
        from scripts.v3.step2_report import read, verify_receipt

        rev = revision(root)
        out = root / "results"
        index = read(out / "comparisons.json")
        sources = {}
        for name in MODELS:
            path = out / name / "model.json"
            require(file_sha256(path) == index["models"][name], "mismatched score")
            model = read(path)
            require(model["revision"] == rev, "changed revision")
            _, receipt = verify_receipt(root, name + "-eval", full=False)
            sources[name] = (receipt, model)
    results = {}
    for name, src in sources.items():
        results[name] = inspect_model(root, name, *src)
        q = results[name]["pooled"]
        print(name, q["exact"]["deadlines"]["0"], q["ideal_motion"]["deadlines"]["0"], flush=True)
    return dict(
        scope="Diagnostic only. Wind, offset 1000, occlusion, seed 1. No actor or policy search.",
        batch="Wave 2" if prior else "recovery",
        deadline="Zero-based index. -1 means impossible. Prefix t fixes actions 0 through t-1.",
        models=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior", action="store_true")
    args = parser.parse_args()
    result = run(args.root, args.prior)
    with args.out.open("x") as fp:
        json.dump(result, fp, sort_keys=True, allow_nan=False)
        fp.write("\n")
