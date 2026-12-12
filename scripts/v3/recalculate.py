"""Replay registered decisions and compute outcomes from the closed local study.

Run from the v3 checkout with --root runs/v3/<run-id>/flight1 --expected <sha>.
The result covers only the named components. Passing CI and deployment require
independent evidence. A partial study cannot produce a verdict.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from flytrack_v3.assessment import attribution, descriptive, speed_test, validate_trace
from flytrack_v3.batch import blocks
from flytrack_v3.failures import summarize
from flytrack_v3.gates import primary_matrix
from flytrack_v3.train import sha256

from scripts.v3.checks import matches
from scripts.v3.evaluate import diagnostics_summary, onset_error
from scripts.v3.provenance import Evidence
from scripts.v3.registry import ROOT, read, write_new
from scripts.v3.selection import ranking
from scripts.v3.training_review import (
    engineering,
    positive,
    reference_rates,
    training_pair,
    world_checks,
)


def episode_order(cfg, variant, seed, world, split):
    if split not in ("selection", "formal"):
        raise ValueError("unexpected episode block")
    selection = split == "selection"
    n = cfg["selection_episodes_per_cell"] if selection else cfg["episodes_per_cell"]
    start = cfg["episode_seeds"][split] + cfg["episode_seeds"]["stride"] * seed
    for stage in cfg["selection"]["candidates"] + [0] if selection else [None]:
        groups = blocks(cfg, variant, world, secondary=not selection, parent_only=stage == 0)
        for analysis, scenario, scale in groups:
            for i in range(n):
                yield dict(
                    stage=stage,
                    analysis=analysis,
                    scenario=scenario,
                    noise_scale=scale,
                    episode_seed=start + i,
                )


def check_file(db, variant, seed, world, motion, models, split):
    key = f"{split}/{variant}/s{seed}/{world}-{motion}"
    folder = db.require(key, "episodes.jsonl", "manifest.json")
    return read_cell(folder, db.cfg, db.expected, variant, seed, world, motion, models, split)


def read_cell(folder, cfg, expected, variant, seed, world, motion, models, split):
    """Validate one pair of files. Only check_file supplies study receipt verification."""
    source = cfg["source"]["commit"]
    path = folder / "episodes.jsonl"
    meta = read(folder / "manifest.json")
    matches(
        meta,
        split=split,
        source=source,
        protocol=expected,
        variant=variant,
        world=world,
        motion=motion,
        episodes=sha256(path),
    )
    positive(meta["seconds"])
    selection = split == "selection"
    if selection:
        matches(meta, seed=seed, models={str(i): v for i, v in enumerate(models)})
    else:
        source_files = read(ROOT / cfg["source"]["files"])
        matches(
            meta,
            train_seed=seed,
            backbone=models[0],
            model=models[1],
            implementation=source_files["scripts/v3/evaluate.py"],
            count=cfg["episodes_per_cell"],
            offset=0,
            device=cfg["hardware"]["gpu"],
            torch=cfg["hardware"]["torch"],
        )
        positive(meta["peak_mib"])
    rows = []
    order = episode_order(cfg, variant, seed, world, split)
    with path.open() as f:
        for line, labels in zip(f, order, strict=True):
            row = json.loads(line)
            stage = labels.pop("stage")
            if selection:
                matches(row, stage=stage)
            elif "stage" in row:
                raise ValueError("selection row in the formal sample")
            matches(
                row,
                run_id=split,
                variant=variant[:-1] + "2" if stage == 0 else variant,
                train_seed=seed,
                world=world,
                motion=motion,
                commit=source,
                artifact_sha256=models[stage if selection else 1],
                **labels,
            )
            validate_trace(row, cfg)
            rows.append(row)
    if selection:
        matches(meta, counts=dict(Counter(str(r["stage"]) for r in rows)))
    else:
        matches(meta, summary=diagnostics_summary(rows))
        onset = onset_error(rows)
        saved = meta["max_onset_error_m"]
        if (onset is None) != (saved is None) or (
            onset is not None and not math.isclose(onset, saved, abs_tol=1e-12)
        ):
            raise ValueError("inconsistent intervention onset")
        if not math.isclose(meta["throughput"] * meta["seconds"], sum(r["steps"] for r in rows)):
            raise ValueError("invalid evaluation throughput")
    return rows, meta


def review_variant(db, variant):
    cfg = db.cfg
    if variant not in cfg["variants"]:
        raise ValueError("unregistered family")
    training = [training_pair(db, variant, s) for s in cfg["train_seeds"]]
    hashes = {}
    models = {}
    validations = {}
    selection = []
    seconds = 0
    for item in training:
        seed = item["seed"]
        models[str(seed)] = item["models"]
        for i, digest in enumerate(item["models"]):
            hashes[seed, i] = digest
        for world, motion in product(cfg["worlds"], cfg["motions"]):
            rows, meta = check_file(db, variant, seed, world, motion, item["models"], "selection")
            key = f"selection-{variant}-s{seed}-{world}-{motion}"
            validations[key] = meta["episodes"]
            selection.extend(rows)
            seconds += meta["seconds"]
    params = {s: cfg["training"]["parameters"] for s in cfg["selection"]["candidates"]}
    decision = ranking(selection, variant, cfg, hashes, params)
    decision.update(
        source=cfg["source"]["commit"], protocol=db.expected, validation=validations, models=models
    )
    path = db.require(f"choice/{variant}", "choice.json") / "choice.json"
    if read(path) != decision:
        raise ValueError(f"selection replay differs: {variant}")
    return dict(
        training=training,
        rows=len(selection),
        seconds=seconds,
        choice=decision,
        sha256=sha256(path),
    )


def review_seal(db):
    cfg = db.cfg
    variants = {v: review_variant(db, v) for v in cfg["variants"]}
    selected = {v: r["choice"]["selected"] for v, r in variants.items()}
    total = sum(r["rows"] for r in variants.values())
    if total != cfg["selection"]["episodes"] or not all(s in (1, 2) for s in selected.values()):
        raise ValueError("ineligible or incomplete selection")
    sealed = db.require("seal", "seal.json") / "seal.json"
    if read(sealed) != dict(
        source=cfg["source"]["commit"],
        protocol=db.expected,
        choices={v: r["sha256"] for v, r in variants.items()},
    ):
        raise ValueError("choice seal differs")
    return dict(
        selected=selected,
        episodes=total,
        sha256=sha256(sealed),
        variants=variants,
        selection_seconds=sum(r["seconds"] for r in variants.values()),
    )


def identity(db, seal, variant, seed):
    cfg = db.cfg
    if variant in cfg["variants"]:
        models = seal["variants"][variant]["choice"]["models"][str(seed)]
        return [models[0], models[seal["selected"][variant]]]
    if variant == "VO-late":
        actual = str(cfg["reference_v1"][seed])
        return [db.registry[variant][actual]["weights.pt"]] * 2
    if variant == "VO2":
        return [db.registry[variant][str(seed)]] * 2
    raise ValueError("unknown reference")


def formal_rows(db, seal):
    cfg = db.cfg
    records, costs = [], []
    for variant, seed, world, motion in product(
        cfg["variants"] + cfg["references"], cfg["train_seeds"], cfg["worlds"], cfg["motions"]
    ):
        if variant == "VO-late" and (world, motion) != ("v1compat", "curved"):
            continue
        refs = identity(db, seal, variant, seed)
        rows, meta = check_file(db, variant, seed, world, motion, refs, "formal")
        for r in rows:
            # The paired wind analysis still needs the final second of contact history.
            if world != "wind" or r["scenario"] != "occlusion" or r["analysis"] != "main":
                r.pop("precontact", None)
            r.pop("tracked_bits")
        records.extend(rows)
        costs.append(
            {
                k: meta[k]
                for k in (
                    "variant",
                    "train_seed",
                    "world",
                    "motion",
                    "seconds",
                    "peak_mib",
                    "throughput",
                    "episodes",
                )
            }
        )
    return records, costs


def cohort_counts(rows, cfg):
    counts = Counter(r["analysis"] for r in rows)
    formal = cfg["formal"]
    expected = dict(
        main=formal["primary"],
        sensitivity=formal["sensitivity"],
        speed_clamp=formal["speed_clamp"],
        odor_swap=formal["window_ablation"] // 2,
        wind_rotate=formal["window_ablation"] // 2,
    )
    if counts != expected or len(rows) != formal["episodes"]:
        raise ValueError(f"incomplete study: {dict(counts)}")
    return dict(counts)


def describe(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    table = []
    for labels, block in groups.items():
        row = dict(zip(keys, labels, strict=True))
        row.update(descriptive(block))
        for k in (
            "mean_distance_m",
            "bearing_error_deg",
            "mean_speed_m_s",
            "within_distance_fraction",
            "end_s",
        ):
            row[k] = mean(r[k] for r in block)
        if row.get("scenario") == "occlusion":
            row["survival"] = mean(r["survived_occlusion"] for r in block)
        table.append(row)
    return table


def registered_tests(rows, cfg):
    counts = cohort_counts(rows, cfg)
    main = [r for r in rows if r["analysis"] == "main"]
    tests = primary_matrix(main, cfg)
    gb = tests["primary"]["G-B"]["meets_gate"]
    interventions = {}
    for variant in ("VO3", "GRU3"):
        whole = attribution(rows, cfg, variant, gb)
        wander = [r for r in rows if r["motion"] == "wander"]
        single = attribution(wander, dict(cfg, motions=["wander"]), variant, gb)
        whole["wander"] = {
            k: single[k]
            for k in ("during", "fixed_window", "eligible", "matched", "max_onset_error_m")
        }
        interventions[variant] = whole
    speed = speed_test(rows, cfg)
    cells = ["variant", "world", "motion", "scenario", "analysis", "noise_scale"]
    return dict(
        counts=counts,
        primary=tests,
        E1=interventions,
        A3=speed,
        descriptive_wind_occlusion=summarize(rows, cfg),
        overall=describe(main, ["variant"]),
        world_scenario=describe(main, ["variant", "world", "scenario"]),
        seed_world_scenario=describe(main, ["variant", "train_seed", "world", "scenario"]),
        cells=describe(rows, cells),
        seed_cells=describe(rows, [*cells, "train_seed"]),
    )


def calculate(root, expected):
    db = Evidence(root, expected)
    audit = world_checks(db)
    seal = review_seal(db)
    train = [t for v in seal["variants"].values() for t in v["training"]]
    rates = engineering(train, reference_rates(db.root.parent, db.cfg), db.cfg)
    rows, costs = formal_rows(db, seal)
    receipts = db.complete()
    report = registered_tests(rows, db.cfg)
    return dict(
        protocol=expected,
        source=db.cfg["source"]["commit"],
        receipts=receipts,
        world_audit=audit,
        selection=seal,
        engineering=rates,
        formal=report,
        formal_costs=costs,
        scope="frozen study and throughput only; CI and deployment scored separately",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = calculate(args.root, args.expected)
    write_new(args.output, result)
    print(
        "Verified",
        len(result["receipts"]),
        "units",
        result["formal"]["counts"],
        sha256(args.output),
    )
