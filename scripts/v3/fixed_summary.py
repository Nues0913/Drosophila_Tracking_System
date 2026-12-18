"""Independently verify the fixed matrix and report paired, seed-level decisions.

No imputation for a missing seed. A missing hypothesis retains its place
in Holm's family (p=1 only internally, the report marks it as untested).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from flytrack_core.contracts import file_sha256
from flytrack_v2.eval.runner import pooled_slope
from flytrack_v2.eval.stats import holm, paired_comparison

from scripts.v3.circuit_compare import _tracking_counts, _window_counts, range_outcome
from scripts.v3.circuit_io import read, write_new
from scripts.v3.circuit_world import summary
from scripts.v3.fixed_eval import (
    CONTROLS,
    E1,
    MATRIX,
    PARENT,
    SPEC_HASH,
    episode_seeds,
    experiments,
)

SEEDS = tuple(range(1, 6))
WORLDS = ("wind", "v1compat")
MOTIONS = ("curved", "wander")
SCENARIOS = ("normal", "occlusion", "noise", "conflict")
VARIANTS = (*PARENT, *CONTROLS)
OUTCOMES = ("success", "target", "wall", "both", "too_far", "other_miss")
TOL = 1e-12


def family(device):
    if re.fullmatch("NVIDIA A100[- ].+", device):
        return "A100"
    if device == "NVIDIA GeForce RTX 3090":
        return "3090"
    raise ValueError("unknown hardware family")


def available(values):
    data = [x for x in values if x is not None]
    return mean(data) if data else None


def validate_record(r, meta, world, motion, trial):
    expected = dict(
        run_id=MATRIX,
        variant=meta["variant"],
        train_seed=meta["seed"],
        world=world,
        motion=motion,
        trial=trial,
        artifact_sha256=meta["dynamics"],
        commit=meta["revision"],
    )
    if any(r.get(k) != v for k, v in expected.items()):
        raise ValueError("unmatched episode or artifact")
    if (
        type(r["episode_seed"]) is not int
        or type(r["collision"]) is not bool
        or type(r["success"]) is not bool
        or r["contact"] not in ("none", "wall", "target", "both")
        or r["collision"] != (r["contact"] != "none")
        or r["noise_scale"] != (0.75 if r["scenario"] == "noise" else None)
    ):
        raise ValueError("invalid episode type, scenario or contact")
    tracked, _ = _tracking_counts(r)
    outcome, count = range_outcome(r)
    if r["outcome"] != (r["contact"] if outcome == "contact" else outcome) or (
        r["far_steps"],
        r["angular_miss_steps"],
    ) != (count or (None, None)):
        raise ValueError("inconsistent outcome")
    if r["scenario"] == "occlusion":
        _window_counts(r, tracked, 159, 759, 0.05)
        if r["occluded_steps"] != max(0, min(760, r["steps"]) - 160):
            raise ValueError("incorrect action window")
        censored = r["reacquisition_censored"]
        t = r["reacquisition_time_s"]
        if (censored is False and (t is None or not 0 <= t <= 22 + 1e-6)) or (
            censored is not False and t is not None
        ):
            raise ValueError("inconsistent reacquisition")
        if r["snapshot_xy"] is not None and (
            len(r["snapshot_xy"]) != 2 or not all(math.isfinite(k) for k in r["snapshot_xy"])
        ):
            raise ValueError("nonfinite paired location")


def load_cell(folder, meta, world, motion, trial):
    key = f"{world}-{motion}-{trial}"
    entry = meta["cells"][key]
    path = folder / (key + ".jsonl")
    if file_sha256(path) != entry["sha256"]:
        raise ValueError("modified episode file")
    rows = [json.loads(k) for k in path.read_text().splitlines()]
    names = experiments(meta["variant"], world)[trial]
    wanted = [(name, i) for name in names for i in episode_seeds(meta["seed"])]
    if [(r["scenario"], r["episode_seed"]) for r in rows] != wanted or entry["summary"] != summary(
        rows
    ):
        raise ValueError("unpaired, reordered or missing episodes")
    for r in rows:
        validate_record(r, meta, world, motion, trial)
    return rows


def load_matrix(folders):
    index = {}
    evidence = {}
    devices = {}
    revisions = set()
    for folder in folders:
        key = folder / "matrix.json"
        meta = read(key)
        variant, seed = meta["variant"], meta["seed"]
        if (
            meta["version"] != MATRIX
            or meta["spec"] != SPEC_HASH
            or not re.fullmatch("[0-9a-f]{40}", meta["revision"])
            or not re.fullmatch("[0-9a-f]{64}", meta["dynamics"])
            or meta["matmul_tf32"] is not False
            or meta["cudnn_tf32"] is not False
            or (variant, seed) in index
            or type(seed) is not int
            or seed not in SEEDS
            or variant not in VARIANTS
        ):
            raise ValueError("wrong or repeated matrix")
        revisions.add(meta["revision"])
        if family(meta["device"]) != devices.setdefault(seed, family(meta["device"])):
            raise ValueError("mixed GPU families in paired seed")
        if set(meta["cells"]) != {
            f"{w}-{m}-{t}" for w in WORLDS for m in MOTIONS for t in experiments(variant, w)
        }:
            raise ValueError("incomplete matrix")
        rows = []
        for w in WORLDS:
            for m in MOTIONS:
                for trial in experiments(variant, w):
                    rows.extend(load_cell(folder, meta, w, m, trial))
        index[variant, seed] = rows
        evidence[f"{variant}-{seed}"] = dict(
            manifest=file_sha256(key),
            device=meta["device"],
            dynamics=meta["dynamics"],
            proofs=meta["proofs"],
            episodes=len(rows),
        )
    if len(revisions) != 1:
        raise ValueError("empty matrix or mixed evaluation revisions")
    return index, evidence


def select(rows, world=None, scenario=None, motion=None, trial="main"):
    return [
        r
        for r in rows
        if r["trial"] == trial
        and (world is None or r["world"] == world)
        and (scenario is None or r["scenario"] == scenario)
        and (motion is None or r["motion"] == motion)
    ]


def profile(rows):
    n = len(rows)
    counts = Counter(r["outcome"] for r in rows)
    output = dict(
        n=n,
        outcomes={k: counts[k] for k in OUTCOMES},
        contact=sum(r["collision"] for r in rows),
        tracking=mean(r["tracking_fraction"] for r in rows),
        mean_speed=mean(r["mean_speed_m_s"] for r in rows),
    )
    if not all(r["scenario"] == "occlusion" for r in rows):
        return output
    recovery = [r for r in rows if r["reacquisition_censored"] is not None]
    yaw = [r["yaw"] for r in rows if r["yaw"]["deviation"] is not None]

    def speed(name):
        a = [r[name + "_speed"] for r in rows]
        n = sum(r["n"] for r in a)
        return dict(steps=n, mean_m_s=sum(r["total"] for r in a) / n if n else None)

    censored = sum(r["reacquisition_censored"] for r in recovery)
    output.update(
        fixed_tracking=mean(r["fixed_window_tracking"] for r in rows),
        survived=sum(r["survived_occlusion"] for r in rows),
        phases={
            k: available(r[k + "_tracking_fraction"] for r in rows)
            for k in ("before", "during", "gap", "after")
        },
        ended_before_release=n - len(recovery),
        at_risk=len(recovery),
        censored=censored,
        censored_fraction=censored / len(recovery) if recovery else None,
        restricted_reacquisition_s=available(
            22.0 if r["reacquisition_censored"] else r["reacquisition_time_s"] for r in recovery
        ),
        deviations=len(yaw),
        censored4=sum(a["recovered4"] is None for a in yaw),
        recovered4=sum(a["recovered4"] is True for a in yaw),
        recovered_before_far4=sum(a.get("back_before_far4") is True for a in yaw),
        speed={k: speed(k) for k in ("occluded", "close", "distant", "aligned_distant")},
    )
    return output


def transitions(before, after):
    def ids(r):
        return (r["train_seed"], r["world"], r["motion"], r["scenario"], r["episode_seed"])

    left = [ids(r) for r in before]
    if len(set(left)) != len(left) or left != [ids(r) for r in after]:
        raise ValueError("a transition needs identical paired episodes")
    table = Counter((a["outcome"], b["outcome"]) for a, b in zip(before, after, strict=True))
    return dict(
        n=len(left),
        new=sum(v for (a, b), v in table.items() if a != "success" and b == "success"),
        lost=sum(v for (a, b), v in table.items() if a == "success" and b != "success"),
        table={a: {b: table[a, b] for b in OUTCOMES} for a in OUTCOMES},
    )


def compare_family(inputs):
    """All thresholds are fractions, positive numbers always favour the candidate."""
    details = {}
    tests = []
    for name, (treated, control, threshold, margin) in inputs.items():
        paired = sorted(set(treated) & set(control))
        delta = {s: treated[s] - control[s] for s in paired}
        if not all(math.isfinite(x) for x in delta.values()):
            raise ValueError("nonfinite seed contrast")
        details[name] = dict(
            paired=paired,
            candidate=treated,
            reference=control,
            delta=delta,
            without_pilot_mean=available(v for s, v in delta.items() if s != 1),
            minimum=threshold,
            margin=margin,
            passed=None,
            p_value=None,
            p_holm=None,
        )
        if tuple(paired) != SEEDS:
            continue
        tests.append(
            paired_comparison(
                name,
                treated,
                control,
                "noninferiority" if margin else "superiority",
                margin=margin,
                protocol_seed=190319,
                draws=10000,
            )
        )
    # A missing co-primary comparison does not shrink the multiplicity correction.
    if tests:
        from dataclasses import replace

        pads = [
            replace(tests[0], name=name, p_value=1.0)
            for name, item in details.items()
            if len(item["paired"]) < 5
        ]
        for test in holm([*tests, *pads])[: len(tests)]:
            item = details[test.name]
            item.update(asdict(test))
            item["passed"] = bool(
                test.passed
                and (item["minimum"] is None or test.difference.mean + TOL >= item["minimum"])
            )
    return details


def e1(index, variant):
    checks = {}
    effects = {}
    for trial in E1[1:]:
        treated = {}
        control = {}
        for seed in SEEDS:
            rows = index.get((variant, seed))
            if not rows:
                continue
            left = select(rows, "wind", "occlusion", trial=E1[0])
            right = select(rows, "wind", "occlusion", trial=trial)
            transitions(left, right)
            gaps = [
                math.dist(a["snapshot_xy"], b["snapshot_xy"])
                for a, b in zip(left, right, strict=True)
                if a["snapshot_xy"] is not None and b["snapshot_xy"] is not None
            ]
            paired = [
                (a["during_tracking_fraction"], b["during_tracking_fraction"])
                for a, b in zip(left, right, strict=True)
                if a["during_tracking_fraction"] is not None
                and b["during_tracking_fraction"] is not None
            ]
            valid = len(gaps) == len(left) == 200 and max(gaps) <= 0.01 and bool(paired)
            checks[f"{seed}-{trial}"] = dict(
                eligible=valid,
                n=len(left),
                matched=len(gaps),
                tracking_pairs=len(paired),
                max_m=max(gaps, default=None),
                over_1cm=sum(d > 0.01 for d in gaps),
            )
            if valid:
                treated[seed] = mean(a for a, b in paired)
                control[seed] = mean(b for a, b in paired)
        effects[trial] = (treated, control, None, 0)
    return dict(premise=checks, tests=compare_family(effects))


def analyze(index):
    missing = [f"{v}-{s}" for v in VARIANTS for s in SEEDS if (v, s) not in index]

    def scores(variant, *filters, metric="success", non_occluded=False, trial="main"):
        output = {}
        for s in SEEDS:
            if (variant, s) not in index:
                continue
            rows = select(index[variant, s], *filters, trial=trial)
            if non_occluded:
                rows = [r for r in rows if r["scenario"] != "occlusion"]
            output[s] = mean(int(r[metric]) for r in rows)
        return output

    def fullmean(a):
        return mean(a.values()) if set(a) == set(SEEDS) else None

    def change(a, b):
        if set(a) != set(b) or set(a) != set(SEEDS):
            return None
        return mean(a[s] - b[s] for s in SEEDS)

    wind = ("wind", "occlusion")
    vo, base = "VO3", "VO2"
    plus = compare_family(
        {
            "success": (scores(vo, *wind), scores(base, *wind), 0.10, 0),
            "fewer_contacts": (
                scores(base, *wind, metric="collision"),
                scores(vo, *wind, metric="collision"),
                0.15,
                0,
            ),
        }
    )
    motions = {
        m: dict(
            success=change(scores(vo, *wind, m), scores(base, *wind, m)),
            fewer_contacts=change(
                scores(base, *wind, m, metric="collision"), scores(vo, *wind, m, metric="collision")
            ),
        )
        for m in MOTIONS
    }
    normal = {w: change(scores(vo, w, "normal"), scores(base, w, "normal")) for w in WORLDS}
    normal_pooled = change(scores(vo, None, "normal"), scores(base, None, "normal"))
    more = change(
        scores(vo, metric="collision", non_occluded=True),
        scores(base, metric="collision", non_occluded=True),
    )
    ga = {w: fullmean(scores(vo, w, "normal", "curved")) for w in WORLDS}
    gate = {
        "G-B": (scores(vo, *wind), scores("V3", *wind), 0.10, 0),
        "G-D": (
            scores(vo, "v1compat", "normal", "curved"),
            scores("VO-late", "v1compat", "normal", "curved"),
            0.10,
            0,
        ),
    }
    eligible = {}
    superior = {}
    for v in ("RW3", "ER3", "GRU2"):
        rate = fullmean(scores(v, None, "normal"))
        eligible[v] = dict(normal=rate, eligible=rate is not None and rate + TOL >= 0.3)
        allowed = scores(v) if eligible[v]["eligible"] else {}
        gate["G-C " + v] = (scores(vo), allowed, None, 0.05)
        superior[v] = (scores(vo), allowed, None, 0)
    primary = compare_family(gate)
    interventions = {v: e1(index, v) for v in ("VO3", "GRU2")}
    slopes = {}
    for s in SEEDS:
        if (vo, s) in index:
            rows = [r["speed_distance"] for r in select(index[vo, s], None, "normal")]
            slopes[s] = dict(aligned=pooled_slope(rows), all=pooled_slope(rows, ""))
    clamp = compare_family(
        {
            "A3": (
                scores(vo, None, "normal"),
                scores(vo, None, "normal", trial="speed_clamp"),
                None,
                0,
            )
        }
    )["A3"]
    contrasts = {}
    per_seed = {}
    for (v, s), rows in index.items():
        per_seed[f"{v}-{s}"] = {
            f"{w}-{m}-{c}": profile(select(rows, w, c, m))
            for w in WORLDS
            for m in MOTIONS
            for c in SCENARIOS
        }
        if v == vo and (base, s) in index:
            for w in WORLDS:
                for m in MOTIONS:
                    contrasts[f"{s}-{w}-{m}"] = transitions(
                        select(index[base, s], w, "occlusion", m), select(rows, w, "occlusion", m)
                    )
    enough = all(len(t["paired"]) == 5 for t in plus.values())
    safe = all(d >= -TOL for x in motions.values() for d in x.values() if d is not None)
    contact_ok = more is not None and more <= 0.02 + TOL
    # Keep the original 256-episode, two-world normal criterion. Report both worlds too.
    preservation = normal_pooled is not None and normal_pooled >= -0.02 - TOL and contact_ok
    gca = [primary["G-C " + v]["passed"] for v in eligible if eligible[v]["eligible"]]
    ga_pass = all(x is not None and x + TOL >= 0.80 for x in ga.values())
    e1_ok = all(x["eligible"] for x in interventions["VO3"]["premise"].values()) and any(
        t["passed"] for t in interventions["VO3"]["tests"].values()
    )
    decisions = dict(
        collision_and_success=(safe and preservation and all(x["passed"] for x in plus.values()))
        if enough
        else None,
        G_A=ga_pass if None not in ga.values() else None,
        G_B=primary["G-B"]["passed"],
        G_D=primary["G-D"]["passed"],
        G_C=all(gca)
        if gca and None not in gca and all(item["normal"] is not None for item in eligible.values())
        else None,
        E1=(primary["G-B"]["passed"] and e1_ok)
        if len(interventions["VO3"]["premise"]) == 10
        and all(x["eligible"] for x in interventions["VO3"]["premise"].values())
        else None,
        A3=(clamp["passed"] and sum((x["aligned"] or 0) > 0 for x in slopes.values()) >= 4)
        if len(slopes) == 5
        else None,
        G_E=None,
        deployment=None,
    )
    return dict(
        spec=SPEC_HASH,
        missing=missing,
        decisions=decisions,
        main=plus,
        by_motion=motions,
        normal_delta=normal,
        pooled_normal_delta=normal_pooled,
        extra_contacts=more,
        curved_normal=ga,
        primary=primary,
        controls=eligible,
        superiority=compare_family(superior),
        interventions=interventions,
        slopes=slopes,
        speed_clamp=clamp,
        changes=contrasts,
        per_seed=per_seed,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data, provenance = load_matrix(args.folders)
    print("VERIFIED", write_new(args.out, dict(manifests=provenance, **analyze(data))))


if __name__ == "__main__":
    main()
