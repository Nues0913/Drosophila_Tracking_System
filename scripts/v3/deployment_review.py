"""Verify both deployment manifests, replay the timing records and score the fixed pairs."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

from flytrack_v3.causal_review import analyze_episode, pool, validate_controller
from flytrack_v3.train import sha256

from scripts.v3 import deployment_matrix as matrix
from scripts.v3.checks import matches
from scripts.v3.deployment_r2 import VIEWS, check_manifest, protocol_files
from scripts.v3.registry import read, write_new


def outcome(row, cfg, gaz):
    """Check the same success and contact rule for both engines, even after a collision."""
    rule = cfg["success_rule"]
    contact = row["contact"]
    if contact not in {"none", "wall", "target", "both"}:
        raise ValueError("unknown contact")
    hit = contact != "none"
    frac = row["tracked_fraction"]
    if not 0 <= frac <= 1 or row["samples"] < 1:
        raise ValueError("invalid tracking result")
    if cfg.get("schema_version") == 2:
        planned = round(cfg["episode_seconds"] / cfg["dt_s"])
        counts = [
            row[k]
            for k in ("tracked_samples", "within_distance_samples", "samples", "scoring_samples")
        ]
        tracked, near, n, total = counts
        if (
            any(type(v) is not int for v in counts)
            or not 0 <= tracked <= near <= n <= total == planned
            or row["duration_s"] != cfg["episode_seconds"]
            or frac != tracked / planned
            or row["within_distance_fraction"] != near / planned
        ):
            raise ValueError("invalid fixed-horizon scoring")
        if gaz:
            start, end = row["episode_start_ns"], row["episode_end_ns"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start < end
                or abs((end - start) - row["elapsed_s"] * 1e9) > 1
                or not math.isfinite(row["elapsed_s"])
            ):
                raise ValueError("invalid episode clock")
    ok = frac >= rule["fraction"] and not hit
    matches(row, success=float(ok), collision_rate=float(hit))
    if gaz:
        dt = cfg["dt_s"]
        duration = min(row["duration_s"], row["elapsed_s"]) if hit else row["duration_s"]
        samples = max(1, math.ceil(duration / dt))
        if not hit and row["elapsed_s"] + 2 * dt < duration:
            raise ValueError("premature termination without contact")
        if not math.isclose(min(1, row["samples"] / samples), row["sample_coverage"]):
            raise ValueError("inconsistent Gazebo truth sample coverage")
        matches(row, measured_duration_s=duration, expected_samples=samples, valid_episode=True)
    else:
        if not hit and row["samples"] != round(cfg["episode_seconds"] / cfg["dt_s"]):
            raise ValueError("premature termination without contact")
        matches(row, reason="collision" if hit else "scenario_complete")
    return dict(success=ok, contact=contact, tracked_fraction=frac, samples=row["samples"])


def timing(data, selected, cell, cfg):
    """Rebuild each episode's contributing command intervals from the unmodified logs."""
    by_episode = defaultdict(list)
    seen = set()
    for t in matrix.read_rows(data / "control_traces.jsonl"):
        if t["command_sequence"] in seen:
            raise ValueError("trace counted twice")
        seen.add(t["command_sequence"])
        if t["episode_id"] in selected:
            by_episode[t["episode_id"]].append(t)
    with (data / "policy.log").open() as f:
        commands, resets = validate_controller(
            f,
            cell.world,
            cfg["deployment"]["watchdog_s"],
            schema_version=cfg.get("schema_version", 1),
        )
    for i, r in selected.items():
        yield i, analyze_episode(r, by_episode[i], commands, resets, cell.world, cfg)


def review_cell(path, decisions, cell, cfg, engine, meta):
    gaz = engine == "gazebo"
    attempts = defaultdict(dict)
    results = []
    delays = defaultdict(list)
    for i, d in enumerate(decisions):
        key = d["attempt"]
        available = not d["unavailable"]
        entry = dict(decision=d, outcome=None, timing=None)
        results.append(entry)
        if available:
            attempts[key][d["episode_id"]] = i
    for key, indices in attempts.items():
        data = path / key / "data"
        rows = matrix.read_rows(data / "episodes.jsonl")
        for j, i in indices.items():
            matches(rows[j], environment_seed=cell.base + i)
            results[i]["outcome"] = outcome(rows[j], cfg, gaz)
        if gaz:
            args = read(data / "launch.json")["arguments"]
            matches(args, clock_ms=meta["clock_ms"], policy_cpu=meta["policy_cpu"])
            for j, (summary, raw) in timing(data, {j: rows[j] for j in indices}, cell, cfg):
                results[indices[j]]["timing"] = summary
                for name, values in raw.items():
                    delays[name].extend(values)
    summary = None
    if cell.purpose == "latency":
        if any(r["timing"] is None for r in results):
            summary = dict(complete=False, passed=False, reason="missing latency episode")
        else:
            summary = pool([r["timing"] for r in results], delays, cfg)
    return results, summary


def review_engine(root, engine, actors, manifest, cfg, expected):
    meta = read(root / "matrix.json")
    table = read(root / "index.json")
    if cfg.get("schema_version") == 2:
        matches(
            meta, occlusion_view=VIEWS[engine], schema_version=2, world_version=cfg["world_version"]
        )
    cards = {a["variant"]: a["files"]["model_card.json"] for a in manifest["actors"]}
    matches(
        meta,
        protocol=expected,
        engine=engine,
        compact=manifest["compact"],
        cards=cards,
        actors=sha256(actors / "deployment.json"),
        seal=manifest["seal"],
        runner=sha256(matrix.__file__),
        scenarios=matrix.scenario_hashes(cfg),
    )
    if engine == "gazebo":
        matches(meta["environment"], FLYTRACK_V3_COMMAND_LOG="1")
    results = {}
    latencies = {}
    index = {}
    missing = 0
    for cell in matrix.cells(cfg, engine):
        path = root / cell.path
        key = str(cell.path)
        decisions = matrix.check_cell(
            path, cell, engine, cfg, cards[cell.variant], manifest["compact"]
        )
        missing += sum(bool(d["unavailable"]) for d in decisions)
        index[key] = sha256(path / "result.json")
        records, latency = review_cell(path, decisions, cell, cfg, engine, meta)
        results[key] = records
        if latency is not None:
            latencies[f"{cell.variant}/{cell.world}"] = latency
    matches(table, results=index, matrix=sha256(root / "matrix.json"), unavailable=missing)
    if {p.parent.relative_to(root).as_posix() for p in root.rglob("result.json")} != set(index):
        raise ValueError("unaccounted deployment cell")
    return dict(
        metadata=meta,
        index=sha256(root / "index.json"),
        unavailable=missing,
        cells=results,
        latency=latencies,
    )


def compare(planar, gazebo, cfg):
    d = cfg["deployment"]
    if (
        not d["pairing"]["require_matching_success_and_contact"]
        or d["target_clock"] != "simulation"
    ):
        raise ValueError("unsupported deployment criteria")
    groups = {f"{v}/{w}": [] for v, w in product(d["actors"], d["worlds"])}
    for cell in matrix.cells(cfg, "planar"):
        key = str(cell.path)
        for i, (a, b) in enumerate(zip(planar["cells"][key], gazebo["cells"][key], strict=True)):
            for result in (a, b):
                matches(result["decision"], environment_seed=cell.base + i)
            x, y = a["outcome"], b["outcome"]
            available = x is not None and y is not None
            groups[f"{cell.variant}/{cell.world}"].append(
                dict(
                    motion=cell.motion,
                    scenario=cell.scenario,
                    seed=cell.base + i,
                    planar=x,
                    gazebo=y,
                    available=available,
                    success_equal=available and x["success"] == y["success"],
                    contact_equal=available and x["contact"] == y["contact"],
                )
            )
    blocks = {}
    for name, pairs in groups.items():
        if len(pairs) != d["episodes_per_actor_world"]:
            raise ValueError("missing deployment pair")
        valid = [p for p in pairs if p["available"]]
        agreement = sum(p["success_equal"] and p["contact_equal"] for p in valid)
        blocks[name] = dict(
            pairs=len(pairs),
            available=len(valid),
            matched=agreement,
            matching_success=sum(p["success_equal"] for p in valid),
            matching_contact=sum(p["contact_equal"] for p in valid),
            captures={k: sum(p[k]["success"] for p in valid) for k in ("planar", "gazebo")},
            collisions={
                k: sum(p[k]["contact"] != "none" for p in valid) for k in ("planar", "gazebo")
            },
            differences=[p for p in pairs if not (p["success_equal"] and p["contact_equal"])],
            passed=agreement == len(pairs),
        )
    return blocks


def calculate(actors, planar, gazebo, expected, origin=None):
    cfg, _ = protocol_files(expected)
    manifest = check_manifest(actors, cfg, expected, True)
    if origin is not None or "origin_sha256" in manifest:
        raise ValueError("unexpected origin for a native deployment")
    a = review_engine(planar, "planar", actors, manifest, cfg, expected)
    b = review_engine(gazebo, "gazebo", actors, manifest, cfg, expected)
    groups = compare(a, b, cfg)
    if set(groups) != set(b["latency"]):
        raise ValueError("wrong latency groups")
    pairing = all(r["passed"] for r in groups.values())
    latency = all(r["passed"] for r in b["latency"].values())
    return dict(
        protocol=expected,
        seal=manifest["seal"],
        occlusion_views=VIEWS,
        world_version=cfg.get("world_version"),
        schema_version=cfg.get("schema_version"),
        actuator_delay=dict(
            source="DiffDrive and policy acceleration limits",
            estimate_ms=25,
            measured=False,
            subtracted_from_latency=False,
        ),
        planar=a,
        gazebo=b,
        pairs=groups,
        pairing_passed=pairing,
        timing_passed=latency,
        passed=pairing and latency,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("actors", "planar", "gazebo", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--expected", required=True)
    p.add_argument("--origin", type=Path)
    args = p.parse_args()
    result = calculate(args.actors, args.planar, args.gazebo, args.expected, args.origin)
    write_new(args.output, result)
    print("REVIEWED", sha256(args.output), result["pairing_passed"], result["timing_passed"])
    raise SystemExit(int(not result["passed"]))
