"""Audit and compare matched development episodes. No formal data are accepted."""

import argparse
import hashlib
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV, SPEED_VARIANT, episode_numbers, settings, summary

KEYS = ("world", "motion", "scenario", "episode_seed")
CONDITIONS = ("normal", "occlusion", "noise", "conflict")


def validate(meta, records):
    cfg, parent = settings()
    minimum = parent["success_rule"]["fraction"]
    key = (meta["world"], meta["motion"])
    study = meta["variant"] == SPEED_VARIANT
    if not study and {"intervention_only", "study_vectors", "control_vectors"}.intersection(meta):
        raise ValueError("study identity on an ordinary circuit")
    if study != (meta.get("intervention_only") is True) or (
        study
        and (
            (meta["n"], meta["offset"], meta["seed"], meta["parent_variant"])
            != (64, 1000, 1, "VO2")
            or not meta.get("study_vectors")
            or not meta.get("control_vectors")
            or meta["study_vectors"] == meta["control_vectors"]
        )
    ):
        raise ValueError("invalid speed study identity")
    if (
        meta["split"] != "development"
        or meta["protocol"] != file_sha256(DEV)
        or key[0] not in cfg["worlds"]
        or key[1] not in cfg["motions"]
        or meta["n"] < 1
        or meta["summary"] != summary(records)
    ):
        raise ValueError("invalid development results")
    ids = episode_numbers(cfg, "development", meta["seed"], meta["offset"], meta["n"])
    expected = {(*key, c, e) for c in CONDITIONS for e in ids}
    for r in records:
        row = tuple(r[k] for k in KEYS)
        if (
            row not in expected
            or r["run_id"] != "development"
            or r["train_seed"] != meta["seed"]
            or r["commit"] != meta["revision"]
            or r["artifact_sha256"] != meta["dynamics"]
            or r["variant"] != meta["variant"]
            or r["noise_scale"] != (cfg["noise_scale"] if r["scenario"] == "noise" else None)
            or type(r["collision"]) is not bool
            or type(r["success"]) is not bool
            or r["contact"] not in ("target", "wall", "both", "none")
            or r["collision"] != (r["contact"] != "none")
            or type(r["steps"]) is not int
            or not 1 <= r["steps"] <= 1200
            or (not r["collision"] and r["steps"] != 1200)
            or not 0 <= r["tracking_fraction"] <= 1
            or r["success"] != (not r["collision"] and r["tracking_fraction"] >= minimum)
        ):
            raise ValueError("overlap, missing seed, or mixed artifacts")
        expected.remove(row)
    if expected:
        raise ValueError("partial development sample")
    return key


def load_grid(archives):
    grid = {}
    meta_identity = None
    items = []
    for name in archives:
        with zipfile.ZipFile(name) as z:
            members = [p for p in z.namelist() if p.endswith("/manifest.json")]
            if not members:
                raise ValueError("no manifest")
            for member in members:
                meta = json.loads(z.read(member))
                body = z.read(member.removesuffix("manifest.json") + "episodes.jsonl")
                if hashlib.sha256(body).hexdigest() != meta["episodes"]:
                    raise ValueError("invalid episodes digest")
                rows = [json.loads(line) for line in body.splitlines()]
                key = validate(meta, rows)
                identity = {
                    k: meta[k]
                    for k in (
                        "seed",
                        "n",
                        "offset",
                        "dynamics",
                        "parent",
                        "parent_variant",
                        "variant",
                    )
                }
                if meta["variant"] == SPEED_VARIANT:
                    identity.update(
                        intervention_only=True,
                        study_vectors=meta["study_vectors"],
                        control_vectors=meta["control_vectors"],
                    )
                if key in grid or meta_identity is not None and meta_identity != identity:
                    raise ValueError("mixed or duplicate evaluation cell")
                meta_identity = identity
                grid[key] = rows
                items.append(
                    dict(
                        source=file_sha256(name),
                        manifest=member,
                        episodes=meta["episodes"],
                        revision=meta["revision"],
                    )
                )
    return grid, meta_identity, items


def range_outcome(row):
    """Decompose full 60 s runs. A collision never supplies a censored survivor."""
    if row["collision"]:
        if row["success"]:
            raise ValueError("contact cannot be successful")
        return "contact", None
    if row["steps"] != 1200:
        raise ValueError("truncated noncontact episode")

    def steps(key):
        fraction = row.get(key)
        if (
            type(fraction) not in (float, int)
            or not math.isfinite(fraction)
            or not 0 <= fraction <= 1
        ):
            raise ValueError("invalid range audit fraction")
        raw = fraction * 1200
        if abs(raw - round(raw)) > 0.0002:
            raise ValueError("fraction cannot be recovered as an integer step count")
        return round(raw)

    tracked = steps("tracking_fraction")
    near = steps("within_distance_fraction")
    if tracked > near or row["success"] != (tracked >= 960):
        raise ValueError("inconsistent tracking and distance counts")
    far = 1200 - near
    outcome = "success" if row["success"] else ("too_far" if far > 240 else "other_miss")
    return outcome, (far, near - tracked)


def range_pairing(before, after):
    """Keep all planned episodes in the four outcomes and compare steps on joint survivors."""
    if not before or before.keys() != after.keys():
        raise ValueError("unpaired range audit")
    outcomes = ("success", "contact", "too_far", "other_miss")
    n = len(before)
    transitions = Counter()
    detailed = Counter()
    a, b = Counter(), Counter()
    common = 0
    left_steps, right_steps = Counter(), Counter()

    def outcome(row, label):
        if label != "contact":
            return label
        if row.get("contact") not in ("target", "wall", "both"):
            raise ValueError("unclassified contact")
        return row["contact"]

    for key, old in before.items():
        left, x = range_outcome(old)
        right, y = range_outcome(after[key])
        a[left] += 1
        b[right] += 1
        transitions[left + "->" + right] += 1
        detailed[outcome(old, left) + "->" + outcome(after[key], right)] += 1
        if x is not None and y is not None:
            common += 1
            for total, (far, angle) in ((left_steps, x), (right_steps, y)):
                total["outside_distance"] += far
                total["near_outside_bearing"] += angle

    def counts(values):
        return {
            **{s: values[s] for s in outcomes},
            "contact_or_too_far": values["contact"] + values["too_far"],
        }

    def step_fractions(values):
        if not common:
            return None
        return {k: v / (1200 * common) for k, v in values.items()}

    first, final = counts(a), counts(b)
    return dict(
        n=n,
        before=first,
        after=final,
        change_pp={k: 100 * (final[k] - first[k]) / n for k in first},
        transitions=dict(sorted(transitions.items())),
        outcome_transitions=dict(sorted(detailed.items())),
        joint_survivors=dict(
            n=common,
            steps=common * 1200,
            before=step_fractions(left_steps),
            after=step_fractions(right_steps),
        ),
    )


def paired(a, b, *, range_audit=False):
    before = {tuple(r[k] for k in KEYS): r for r in a}
    after = {tuple(r[k] for k in KEYS): r for r in b}
    if not a or len(before) != len(a) or len(after) != len(b) or set(before) != set(after):
        raise ValueError("cannot align development episodes")

    def outcome(r):
        return "success" if r["success"] else ("miss" if not r["collision"] else r["contact"])

    transition = {}
    for k, r in before.items():
        x = outcome(r) + "->" + outcome(after[k])
        transition[x] = transition.get(x, 0) + 1
    result = dict(
        n=len(a),
        transitions=transition,
        success_pp=100 * (sum(r["success"] for r in b) - sum(r["success"] for r in a)) / len(a),
        collision_pp=100
        * (sum(r["collision"] for r in b) - sum(r["collision"] for r in a))
        / len(a),
    )
    if range_audit:
        result["range"] = range_pairing(before, after)
        result["contact_counts"] = {
            label: {k: sum(r["contact"] == k for r in rows) for k in ("target", "wall", "both")}
            for label, rows in (("before", a), ("after", b))
        }
    return result


def wind_pair(cells, first, second):
    """A new episode block cannot replace the original four-cell development gate."""
    if (
        (first["n"], first["offset"]) != (64, 25000)
        or first["seed"] not in (1, 2)
        or set(cells) != {("wind", "wander"), ("wind", "curved")}
        or first["parent_variant"] != "VO2"
        or first["variant"] not in ("VO2", "VO3")
        or second["variant"] != "VO3"
        or first["dynamics"] == second["dynamics"]
        or any(first[k] != second[k] for k in ("seed", "n", "offset", "parent", "parent_variant"))
    ):
        raise ValueError("unregistered wind replication pair")


def compare(first, second, *, range_audit=False, wind_replication=False):
    a, i, refs = load_grid(first)
    b, j, models = load_grid(second)
    if (
        not a
        or set(a) != set(b)
        or any(i[k] != j[k] for k in ("seed", "n", "offset", "parent", "parent_variant"))
    ):
        raise ValueError("development grids do not match")
    if wind_replication:
        wind_pair(a, i, j)
        range_audit = True
    elif range_audit and (
        (i["n"], i["offset"]) != (64, 1000)
        or set(a) != {(w, m) for w in ("wind", "v1compat") for m in ("wander", "curved")}
    ):
        raise ValueError("range audit requires all four paired development cells")
    out = {}
    for world in sorted({w for w, m in a}):
        results = []
        for x in (a, b):
            results.append([r for k, v in x.items() if k[0] == world for r in v])
        out[world] = dict(
            before=summary(results[0]),
            after=summary(results[1]),
            paired={
                c: paired(
                    *[[r for r in v if r["scenario"] == c] for v in results],
                    range_audit=range_audit,
                )
                for c in CONDITIONS
            },
            motions={
                m: {
                    c: paired(
                        [r for r in a[w, m] if r["scenario"] == c],
                        [r for r in b[w, m] if r["scenario"] == c],
                        range_audit=range_audit,
                    )
                    for c in CONDITIONS
                }
                for w, m in sorted(a)
                if w == world
            },
        )
    report = dict(before=i, after=j, files=[refs, models], split="development", worlds=out)
    if wind_replication:
        report["scope"] = "wind replication only"
    return report


def development_targets(report):
    """Show distances to the joint behavior targets. No inference from one seed."""
    old, new = report["before"], report["after"]
    worlds = report["worlds"]
    if (
        report["split"] != "development"
        or set(worlds) != {"wind", "v1compat"}
        or (old["variant"], new["variant"]) != ("VO2", "VO3")
        or any(row["parent_variant"] != "VO2" for row in (old, new))
        or (old["n"], old["offset"]) != (64, 1000)
        or any(old[k] != new[k] for k in ("parent", "seed", "n", "offset"))
        or old["dynamics"] == new["dynamics"]
    ):
        raise ValueError("require the complete paired VO2 development grid")
    normal = visible = 0
    for cell in worlds.values():
        if set(cell["motions"]) != {"wander", "curved"}:
            raise ValueError("missing motion")
        for case in CONDITIONS:
            a, b = cell["before"][case], cell["after"][case]
            if a["n"] != 128 or b["n"] != a["n"]:
                raise ValueError("incomplete cell")
            if case == "normal":
                normal += b["success"] - a["success"]
            if case != "occlusion":
                visible += b["collision"] - a["collision"]

    wind = worlds["wind"]
    before, after = (wind[key]["occlusion"] for key in ("before", "after"))
    avoided = before["collision"] - after["collision"]
    gained = after["success"] - before["success"]
    checks = {
        "collision_reduction": 100 * avoided >= 15 * before["n"],
        "success_gain": 100 * gained >= 10 * before["n"],
        "pooled_normal": 100 * normal >= -2 * 256,
        "pooled_non_occluded_contacts": 100 * visible <= 2 * 768,
    }
    for motion, rows in wind["motions"].items():
        pair = rows["occlusion"]
        if pair["n"] != 64:
            raise ValueError("incomplete paired motion")
        checks[motion] = pair["success_pp"] >= 0 and pair["collision_pp"] <= 0
    # Counts come from the same episode identities. The net decrease alone
    # cannot distinguish rescued tracking from a change in failure mode.
    transitions = wind["paired"]["occlusion"]["transitions"]
    contact = ("target", "wall", "both")
    return dict(
        scope="single-seed development only",
        net_contacts_avoided=avoided,
        net_successes_gained=gained,
        contacts_to_success=sum(transitions.get(x + "->success", 0) for x in contact),
        contacts_to_miss=sum(transitions.get(x + "->miss", 0) for x in contact),
        normal_change_pp=100 * normal / 256,
        non_occluded_contacts_change_pp=100 * visible / 768,
        checks=checks,
    )


def offset_sensitivity(primary, repeat):
    """Report reversals on the same two actors, without pooling offsets or testing them."""
    if (
        primary["split"] != "development"
        or repeat["split"] != "development"
        or set(primary["worlds"]) != {"wind", "v1compat"}
        or set(repeat["worlds"]) != {"wind"}
        or repeat.get("scope") != "wind replication only"
        or any(
            primary[k]["offset"] != 1000 or dict(primary[k], offset=25000) != repeat[k]
            for k in ("before", "after")
        )
    ):
        raise ValueError("need the same actors in both wind blocks")
    a, b = (r["worlds"]["wind"] for r in (primary, repeat))
    motions = {"wander", "curved"}
    if set(a["motions"]) != motions or set(b["motions"]) != motions:
        raise ValueError("need both motions")
    wind_pair({("wind", m) for m in motions}, repeat["before"], repeat["after"])

    def differences(first, second, n):
        if first["n"] != n or second["n"] != n:
            raise ValueError("incomplete wind block")

        def change(row):
            counts = row["range"]
            contacts = row["contact_counts"]
            return {
                k: source["after"][k] - source["before"][k]
                for source in (counts, contacts)
                for k in source["before"]
            }

        x, y = change(first), change(second)
        return dict(
            n_per_block=n,
            delta_1000=x,
            delta_25000=y,
            reversed=[k for k in ("success", "contact") if x[k] * y[k] < 0],
        )

    return {
        m: {case: differences(left[case], right[case], n) for case in CONDITIONS}
        for m, left, right, n in (
            ("pooled_motions", a["paired"], b["paired"], 128),
            *((m, a["motions"][m], b["motions"][m], 64) for m in sorted(motions)),
        )
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after"):
        parser.add_argument("--" + key, nargs="+", type=Path, required=True)
        parser.add_argument("--repeat-" + key, nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--development-targets", action="store_true")
    parser.add_argument(
        "--range-audit", action="store_true", help="paired full-episode range failures"
    )
    parser.add_argument(
        "--wind-replication", action="store_true", help="separate paired wind audit at offset 25000"
    )
    args = parser.parse_args()
    if (args.repeat_before or args.repeat_after) and (
        not args.repeat_before or not args.repeat_after or args.wind_replication
    ):
        parser.error("provide both repeat grids alongside the full development pair")
    report = compare(
        args.before,
        args.after,
        range_audit=args.range_audit or bool(args.repeat_before),
        wind_replication=args.wind_replication,
    )
    if args.development_targets:
        report["development_targets"] = development_targets(report)
    if args.repeat_before:
        repeat = compare(args.repeat_before, args.repeat_after, wind_replication=True)
        report["offset_sensitivity"] = offset_sensitivity(report, repeat)
        report["wind_replication"] = repeat
    print(write_new(args.out, report))
    for w, result in report["worlds"].items():
        for c, v in result["paired"].items():
            print(w, c, v["n"], v["success_pp"], v["collision_pp"], result["after"][c]["contact"])
