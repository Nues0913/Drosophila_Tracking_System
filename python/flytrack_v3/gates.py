"""Check the primary performance matrix independently of all deployment gates."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from statistics import mean

from flytrack_v2.eval.stats import gate_passes, holm, paired_comparison

from .train import reject_r1

KEYS = ("variant", "train_seed", "world", "motion", "scenario", "episode_seed")


def expected(protocol):
    ranges = protocol["episode_seeds"]
    for v, s, w, m, c in product(
        [*protocol["variants"], *protocol["references"]],
        protocol["train_seeds"],
        protocol["worlds"],
        protocol["motions"],
        protocol["scenarios"],
    ):
        if v == "VO-late" and (w, m, c) != ("v1compat", "curved", "normal"):
            continue
        first = ranges["formal"] + s * ranges["stride"]
        for e in range(protocol["episodes_per_cell"]):
            yield (v, s, w, m, c, first + e)


def _validate(rows, protocol):
    missing = set(expected(protocol))
    artifacts = {}
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        if key not in missing:
            raise ValueError(f"duplicate or out-of-grid record: {key}")
        missing.remove(key)
        variant, _, _, _, scenario, _ = key
        sha = row["artifact_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", sha) or artifacts.setdefault(key[:2], sha) != sha:
            raise ValueError("mismatched artifact")
        if row["noise_scale"] != (protocol["noise_scale"] if scenario == "noise" else None):
            raise ValueError("unexpected noise scale")
        if any(type(row[k]) is not bool for k in ("success", "collision")):
            raise ValueError("outcomes must be booleans")
        tracked = row["tracking_fraction"]
        if not math.isfinite(tracked) or not 0 <= tracked <= 1:
            raise ValueError("invalid tracking fraction")
        if row["success"] != (
            not row["collision"] and tracked >= protocol["success_rule"]["fraction"]
        ):
            raise ValueError("inconsistent success")
        if not 1 <= row["steps"] <= 1200 or (not row["collision"] and row["steps"] != 1200):
            raise ValueError("invalid episode length")
        if variant != "VO-late":
            code = row["contact"]
            if (
                code not in ("none", "target", "wall", "both")
                or (code != "none") != row["collision"]
            ):
                raise ValueError("inconsistent contact")
    if missing:
        raise ValueError(f"{len(missing)} missing episodes")


def primary_matrix(rows, protocol):
    """Return individual checks, never an all-gates verdict or a partial-test pass."""
    reject_r1()
    rows = list(rows)
    _validate(rows, protocol)
    gates = protocol["gates"]
    stats = protocol["statistics"]

    def rates(variant, field="success", **selection):
        values = defaultdict(list)
        for r in rows:
            if r["variant"] == variant and all(r[k] in values_ for k, values_ in selection.items()):
                values[r["train_seed"]].append(int(r[field]))
        return {s: mean(xs) for s, xs in values.items()}

    def test(name, a, b, margin=None):
        return paired_comparison(
            name,
            a,
            b,
            "superiority" if margin is None else "noninferiority",
            margin=0 if margin is None else -margin,
            draws=stats["bootstrap_resamples"],
            confidence=stats["confidence"],
        )

    def family(name, comparisons, minima):
        if [c.name for c in comparisons] != stats["families"][name]:
            raise ValueError("incomplete family")
        result = {}
        for c in holm(comparisons, alpha=stats["alpha"]):
            result[c.name] = {**asdict(c), "meets_gate": gate_passes(c, minima.get(c.name))}
        return result

    normal = {"scenario": ["normal"]}
    curved = {**normal, "motion": ["curved"]}
    puff = {**curved, "world": ["v1compat"]}
    occlusion = {"world": ["wind"], "scenario": ["occlusion"]}
    ca = gates["collision"]
    reduction = test(
        "collision_reduction",
        rates("VO2", "collision", **occlusion),
        rates("VO3", "collision", **occlusion),
    )
    gain = test("success_gain", rates("VO3", **occlusion), rates("VO2", **occlusion))
    collision = family(
        "collision",
        [reduction, gain],
        {
            "collision_reduction": ca["min_collision_reduction"],
            "success_gain": ca["min_success_gain"],
        },
    )

    def diff(field, **where):
        return mean(rates("VO3", field, **where).values()) - mean(
            rates("VO2", field, **where).values()
        )

    guards = {
        "normal": diff("success", **normal) >= -ca["normal_max_success_drop"] - 1e-12,
        "visible": diff("collision", scenario=["normal", "noise", "conflict"])
        <= ca["non_occlusion_max_collision_increase"] + 1e-12,
    }
    for motion in protocol["motions"]:
        guards[motion] = (
            diff("success", motion=[motion], **occlusion) >= 0
            and diff("collision", motion=[motion], **occlusion) <= 0
        )
    controls = ("RW3", "ER3", "GRU3")
    qualified = {
        v: mean(rates(v, **normal).values()) >= gates["G-C"]["min_control_normal"] for v in controls
    }
    primary = family(
        "primary",
        [
            test("G-B", rates("VO3", **occlusion), rates("V3", **occlusion)),
            *[
                test(f"G-C_{v[:-1]}", rates("VO3"), rates(v), gates["G-C"]["margin"])
                for v in controls
            ],
            test("G-D", rates("VO3", **puff), rates("VO-late", **puff)),
        ],
        {"G-B": gates["G-B"]["min_gain"], "G-D": gates["G-D"]["min_gain"]},
    )
    for v, ok in qualified.items():
        if not ok:
            primary[f"G-C_{v[:-1]}"]["meets_gate"] = False
    ga = {w: mean(rates("VO3", world=[w], **curved).values()) for w in protocol["worlds"]}
    return {
        "scope": "primary_only",
        "n": len(rows),
        "normal_curved": ga,
        "G-A": all(x >= gates["G-A"]["min_curved_normal_each_world"] for x in ga.values()),
        "qualified": qualified,
        "primary": primary,
        "collision": collision,
        "guards": guards,
        "collision_gate": all(guards.values()) and all(c["meets_gate"] for c in collision.values()),
    }
