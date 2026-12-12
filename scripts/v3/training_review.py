"""Recount training cost and the independent world checks from archived run files."""

import hashlib
import json
import math
import zipfile
from itertools import product

from flytrack_v3.train import sha256

from scripts.v3.evaluate import protocol_files
from scripts.v3.registry import ROOT, read
from scripts.v3.sync_results import safe_name


def matches(row, **items):
    for key, expected in items.items():
        if row[key] != expected:
            raise ValueError(f"unexpected {key}: {row[key]!r}, expected {expected!r}")


def positive(value):
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError("expected finite positive cost")
    return value


def rate(value):
    if not 0 <= value <= 1:
        raise ValueError("invalid proportion")
    return value


def world_checks(db):
    cfg, parent = protocol_files(db.expected)
    rules = parent["world_audits"]
    table = {}
    for w, m, c in product(cfg["worlds"], cfg["motions"], cfg["scenarios"]):
        name = f"{w}-{m}-{c}"
        file = name + ".json"
        r = read(db.require("audit", file) / file)
        matches(
            r,
            world=w,
            target_motion=m,
            scenario=c,
            protocol=db.expected,
            source=cfg["source"]["commit"],
            episodes=rules["episodes_per_scenario"],
            environment_seed_start=cfg["episode_seeds"]["audit"],
            options=dict(
                episode_seconds=cfg["episode_seconds"],
                target_motion=m,
                plume_model="puff",
                domain_randomization=False,
            ),
            thresholds=dict(
                max_blind_success=rules["blind_fixed_action_max_success"],
                min_teacher_success=rules["privileged_teacher_min_success"],
            ),
        )
        blind = r["blind_policies"]
        if set(blind) != set(rules["blind_policies"]):
            raise ValueError("incomplete blind controls")
        teacher = rate(r["teacher"]["success_rate"])
        maximum = max(rate(v["success_rate"]) for v in blind.values())
        odor, memory = None, None
        if (w, c) == ("wind", "occlusion"):
            odor = rate(r["occlusion_teachers"]["odor_teacher"]["success_rate"])
            memory = rate(r["occlusion_teachers"]["memory_only"]["success_rate"])
        passed = (
            maximum <= rules["blind_fixed_action_max_success"]
            and teacher >= rules["privileged_teacher_min_success"]
            and (odor is None or odor >= rules["odor_teacher_min_occlusion_success"])
        )
        if passed != r["passed"] or passed == bool(r["failures"]):
            raise ValueError("audit result disagrees with recomputed thresholds")
        table[name] = dict(
            passed=passed,
            teacher=teacher,
            max_blind=maximum,
            odor=odor,
            memory_only=memory,
            seconds=positive(r["seconds"]),
        )
    return dict(cells=table, passed=all(row["passed"] for row in table.values()))


def training_pair(db, variant, seed):
    cfg = db.cfg
    backbone = db.registry[variant[:-1] + "2"][str(seed)]
    cumulative, episodes, samples = [], 0, 0
    heads = [backbone]
    reports = []
    sources = read(ROOT / cfg["source"]["files"])
    hw = cfg["hardware"]
    for n, recipe in enumerate(cfg["training"]["stages"], 1):
        worlds = cfg["training"]["worlds"]
        folder = db.require(
            f"fit/{variant}/s{seed}/stage{n}",
            "head/head.pt",
            "head/model_card.json",
            "head/checkpoint.pt",
            "progress.json",
            "train.log",
            *(f"{w}/manifest.json" for w in worlds),
        )
        progress = read(folder / "progress.json")
        card = read(folder / "head/model_card.json")
        matches(progress, device=hw["gpu"])
        collect_s = 0
        for w in worlds:
            item = read(folder / w / "manifest.json")
            matches(
                item["meta"],
                split="explore",
                device="cuda",
                torch=hw["torch"],
                actor_source=sources["python/flytrack_v3/memory.py"],
                collector=sources["scripts/v3/collect_memory.py"],
                readout=heads[1] if n == 2 else None,
            )
            if not 0 < item["samples"] <= sum(recipe["counts"]) * 1200:
                raise ValueError("training sample count out of bounds")
            cumulative.append(item["sha256"])
            episodes += sum(recipe["counts"])
            samples += item["samples"]
            collect_s += positive(item["seconds_with_write"])
        matches(card, episodes=episodes, length=1200, samples=samples)
        matches(
            card["settings"],
            torch=hw["torch"],
            data=cumulative,
            actor_source=sources["python/flytrack_v3/memory.py"],
            train_source=sources["python/flytrack_v3/learn.py"],
        )
        if positive(card["seconds"]) + collect_s > positive(progress["seconds"]) + 1e-6:
            raise ValueError("wall time excludes collection or fit")
        heads.append(card["weights"])
        reports.append(
            dict(
                seed=seed,
                stage=n,
                step=progress["step"],
                optimizer_seed=progress["optimizer_seed"],
                checkpoint=progress["checkpoint"],
                cumulative=samples,
                new_samples=progress["samples"],
                seconds=progress["seconds"],
                collect_s=collect_s,
                fit_s=card["seconds"],
                peak_mib=positive(progress["peak_mib"]),
            )
        )
    if len(set(cumulative)) != len(cumulative) or sum(r["new_samples"] for r in reports) != samples:
        raise ValueError("duplicate training samples or mismatched total")
    return dict(variant=variant, seed=seed, models=heads, costs=reports)


def checkpoint(folder):
    sums = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        if name in sums or sha256(folder / safe_name(name)) != digest:
            raise ValueError("invalid reference files")
        sums[name] = digest
    if sha256(folder / "checkpoint.pt.readback") != sums["checkpoint.pt"]:
        raise ValueError("wrong reference checkpoint read back")
    return sums["checkpoint.pt"]


def reference_rates(root, cfg):
    hw = cfg["hardware"]
    script = sha256(ROOT / "scripts/v3/reference_bench.py")
    archive = root / "evidence/ref1.zip"
    if sha256(archive) != archive.with_suffix(".zip.sha256").read_text().split()[0]:
        raise ValueError("wrong V1 reference")
    with zipfile.ZipFile(archive) as z:
        v1 = json.loads(z.read("ref1/benchmark.json"))
        matches(v1, mode="v1", script=script, device=hw["gpu"], torch=hw["torch"])
        for run, n in zip(v1["samples"], cfg["engineering"]["v1_batch_updates"], strict=True):
            folder = root / "ref1" / str(run["steps"])
            sha = checkpoint(folder)
            progress = read(folder / "progress.json")
            matches(run, updates=n, steps=2048 * n)
            matches(progress, phase="complete", seed=0, environment_steps=run["steps"])
            if progress != json.loads(z.read(f"ref1/ppo_{n}/progress.json")):
                raise ValueError("unregistered reference run")
            if (
                hashlib.sha256(z.read(f"ref1/ppo_{n}/training_checkpoint.pt")).hexdigest() != sha
                or json.loads(z.read(f"ref1/timing-{n}.json")) != run
            ):
                raise ValueError("V1 checkpoint or timing differs from archived data")
            run["checkpoint"] = sha
    a, b = v1["samples"]
    speed = positive(b["steps"] - a["steps"]) / positive(b["seconds"] - a["seconds"])
    if not math.isclose(v1["steps_per_s"], speed):
        raise ValueError("V1 throughput mismatch")
    second = []
    for n, filename in [
        (1, "interrupted"),
        (cfg["engineering"]["v2_diagnostic_updates"], "benchmark"),
    ]:
        folder = root / "ref2" / str(n * 32768)
        meta = read(folder / f"{filename}.json")
        settings = read(folder / "config.json")
        matches(
            settings,
            seed=meta["seed"],
            init_artifact_sha256=meta["init"],
            device="cuda:0",
            rows=1024,
            rollout_steps=32,
            updates=4,
        )
        matches(
            meta, config=hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        )
        matches(
            meta,
            mode="v2",
            script=script,
            device=hw["gpu"],
            torch=hw["torch"],
            checkpoint=checkpoint(folder),
            seed=1,
            updates=n,
            steps=n * 32768,
            initial=0 if not second else second[0]["steps"],
        )
        if not math.isclose(
            meta["steps_per_s"], (meta["steps"] - meta["initial"]) / positive(meta["seconds"])
        ):
            raise ValueError("V2 throughput mismatch")
        second.append(meta)
    if any(second[0][k] != second[1][k] for k in ("config", "init", "seed")):
        raise ValueError("wrong V2 continuation")
    return {"V1": v1, "V2": second[1], "V2_interrupted": second[0]}


def engineering(training, references, cfg):
    """Report only the measured speed component. CI is a separate requirement."""
    expected = set(product(cfg["variants"], cfg["train_seeds"], cfg["selection"]["candidates"]))
    observed = set()
    costs = {}
    for row in training:
        v = row["variant"]
        for item in row["costs"]:
            if item["seed"] != row["seed"]:
                raise ValueError("different seed")
            key = (v, row["seed"], item["stage"])
            if key not in expected or key in observed:
                raise ValueError("unknown or duplicate training cost")
            observed.add(key)
            cost = costs.setdefault(v, dict(steps=0, seconds=0, peak_mib=0))
            cost["steps"] += positive(item["new_samples"])
            cost["seconds"] += positive(item["seconds"])
            cost["peak_mib"] = max(cost["peak_mib"], positive(item["peak_mib"]))
    total = sum(x["steps"] for x in costs.values())
    if observed != expected or total > cfg["training"]["upper_bound_env_steps"]:
        raise ValueError("incomplete matrix or exceeded budget")
    for item in costs.values():
        item["steps_per_s"] = item["steps"] / item["seconds"]
    speed = costs[cfg["engineering"]["variant"]]["steps_per_s"]
    ratio = {v: speed / positive(references[v]["steps_per_s"]) for v in ("V1", "V2")}
    return dict(
        scope="throughput_only",
        total_steps=total,
        costs=costs,
        references=references,
        ratio=ratio,
        speed_passed=ratio["V1"] >= cfg["gates"]["G-E"]["min_throughput_ratio"],
    )
