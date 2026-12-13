"""Offline replay of deployed command timestamps. No ROS imports or inference inputs."""

import json
import math
from collections import Counter, defaultdict
from itertools import pairwise

import numpy as np

SENSORS = ("left", "right", "odor", "wind")
STAGES = ("source_to_ros_ingress", "corruption", "sensory_dds", "input_wait", "control")
TIMES = (
    "source_monotonic_ns",
    "ros_ingress_monotonic_ns",
    "forward_monotonic_ns",
    "policy_received_monotonic_ns",
)


def validate_controller(lines, world, watchdog_s, *, schema_version=1):
    """Rebuild the two reset barriers and verify the actor was armed only by fresh inputs."""
    names = SENSORS if world == "wind" else SENSORS[:3]
    records = {}
    resets = []
    armed = False
    last = None
    for line in lines:
        if not line.startswith("CONTROL "):
            continue
        r = json.loads(line[8:])
        now = r["stamp_ns"]
        if type(now) is not int or now < 0:
            raise ValueError("invalid control stamp")
        if r["event"] == "reset":
            resets.append(r)
            armed = False
            last = now
            continue
        if r["event"] != "command":
            raise ValueError("controller reported an inference failure")
        seq = r["sequence"]
        flags = r["valid"]
        stamps = r["sensor_stamps_ns"]
        if (
            type(seq) is not int
            or seq != len(records)
            or len(flags) != len(names)
            or len(stamps) != len(names)
            or any(type(v) is not bool for v in flags)
            or not 0 < r["started_ns"] <= r["published_ns"]
            or r["thread_cpu_ns"] < 0
        ):
            raise ValueError("invalid command history")
        if seq and r["started_ns"] < records[seq - 1]["published_ns"]:
            raise ValueError("controller time regressed")
        if seq and records[seq - 1]["epoch"] == len(resets) and now <= records[seq - 1]["stamp_ns"]:
            raise ValueError("duplicate or regressing command timestamp")
        expired = []
        for name, stamp, ok in zip(names, stamps, flags, strict=True):
            if stamp is not None and (type(stamp) is not int or stamp < 0):
                raise ValueError("invalid sensor stamp")
            if stamp is not None and now - stamp > watchdog_s * 1e9 + 1:
                expired.append(name)
            if ok and (
                stamp is None
                or now - stamp < -1001
                or now - stamp > watchdog_s * 1e9 + 1
                or (last is not None and stamp <= last)
            ):
                raise ValueError("controller accepted stale data or an earlier reset epoch")
        if all(flags):
            armed = True
        speed, turn = r["action"]
        if (
            r["armed"] != armed
            or r["inference"] != (armed and (schema_version == 2 or any(flags)))
            or ((not r["inference"] or not any(flags)) and (speed != 0 or turn != 0))
            or not -1e-6 <= speed <= 0.500001
            or not abs(turn) <= 1.500001
        ):
            raise ValueError("watchdog, reset, or action violation")
        records[seq] = dict(r, epoch=len(resets), expired=expired)
    if not records or not resets:
        raise ValueError("no command or reset history")
    return records, resets


def trace_delays(trace, command, world):
    """Check every source timestamp, then take the oldest actual contributing sensor."""
    names = SENSORS if world == "wind" else SENSORS[:3]
    start = trace["control_started_monotonic_ns"]
    end = trace["command_published_monotonic_ns"]
    domain = trace["clock_domain"]
    if (
        command["sequence"] != trace["command_sequence"]
        or command["stamp_ns"] != trace["command_sim_stamp_ns"]
        or not command["inference"]
        or command["started_ns"] != start
        or command["published_ns"] != end
    ):
        raise ValueError("trace and command publisher disagree")
    required = {
        name: stamp
        for name, stamp, valid in zip(
            names, command["sensor_stamps_ns"], command["valid"], strict=True
        )
        if valid
    }
    values = []
    accepted = bool(domain and required)
    for sample in trace["samples"]:
        name = sample["sensor"]
        if name not in required:
            raise ValueError("extra or duplicate contributing sensor")
        stamp = required.pop(name)
        times = [sample[k] for k in TIMES] + [start, end]
        valid = (
            sample["clock_domain"] == domain
            and all(t > 0 for t in times)
            and all(a <= b for a, b in pairwise(times))
        )
        if valid != sample["causal_clock_valid"] or (
            valid and abs(stamp - sample["source_stamp_ns"]) > 1
        ):
            raise ValueError("inconsistent sensor identity or timestamp ordering")
        accepted &= valid
        values.append(times)
    if required or accepted != trace["causal_clock_valid"]:
        raise ValueError("incomplete trace or inconsistent clock flag")
    if not accepted:
        return None
    delays = {stage: max(t[i + 1] - t[i] for t in values) / 1e6 for i, stage in enumerate(STAGES)}
    delays.update(
        sensor_to_command=(end - min(t[0] for t in values)) / 1e6,
        thread_cpu=command["thread_cpu_ns"] / 1e6,
    )
    return delays


def percentiles(delays):
    return {
        k: dict(
            p50_ms=float(np.percentile(v, 50)),
            p95_ms=float(np.percentile(v, 95)),
            max_ms=float(max(v)),
        )
        for k, v in delays.items()
        if v
    }


def analyze_episode(row, traces, commands, resets, world, cfg):
    """Use the actual command interval for each episode, excluding inter-episode pauses."""
    ordered = sorted(traces, key=lambda r: r["command_sequence"])
    ids = [r["command_sequence"] for r in ordered]
    if (
        len(ids) != len(set(ids))
        or len(ids) != row["causal_wall_trace_samples"]
        or any(t["episode_id"] != row["episode_id"] for t in ordered)
    ):
        raise ValueError("wrong or duplicate trace records")
    if not ids:
        return dict(samples=0, valid_samples=0, complete=False), {}
    if ids[0] < 0 or ids[-1] >= len(commands):
        raise ValueError("trace without a command")
    selected = [commands[i] for i in range(ids[0], ids[-1] + 1)]
    epoch = selected[0]["epoch"]
    if (
        epoch != 2 * (row["episode_id"] + 1)
        or epoch > len(resets)
        or any(c["epoch"] != epoch for c in selected)
        or len({t["clock_domain"] for t in traces}) != 1
    ):
        raise ValueError("missing reset pair or changed clock domain")
    delays = defaultdict(list)
    for trace in ordered:
        values = trace_delays(trace, commands[trace["command_sequence"]], world)
        if values:
            for k, v in values.items():
                delays[k].append(v)
    n = len(delays["sensor_to_command"])
    if n != len(ids) - row["causal_wall_invalid_traces"] or not math.isclose(
        n / len(ids), row["causal_wall_trace_coverage"]
    ):
        raise ValueError("incorrect causal coverage")
    quantiles = percentiles(delays)
    for k, stats in quantiles.items():
        if k == "thread_cpu":
            continue
        for level in ("p50_ms", "p95_ms"):
            if not math.isclose(stats[level], row[f"{k}_wall_{level}"], abs_tol=1e-6):
                raise ValueError("recorded latency differs from contributing source times")
    sim = selected[-1]["stamp_ns"] - selected[0]["stamp_ns"]
    wall = selected[-1]["published_ns"] - selected[0]["published_ns"]
    if len(selected) > 1 and (
        min(sim, wall) <= 0 or any(a["stamp_ns"] >= b["stamp_ns"] for a, b in pairwise(selected))
    ):
        raise ValueError("nonpositive timing interval")
    counts = sum(c["inference"] for c in selected)
    nominal = cfg["deployment"]["frequency_hz"]
    intervals = len(selected) - 1
    period = round(1e9 * cfg["deployment"].get("max_command_interval_s", 1 / nominal))
    gaps = [b["stamp_ns"] - a["stamp_ns"] for a, b in pairwise(selected)]
    if cfg.get("schema_version") == 2:
        # Do not let a missing prefix or suffix disappear from a fast middle span.
        edges = [
            selected[0]["stamp_ns"] - row["episode_start_ns"],
            row["episode_end_ns"] - selected[-1]["stamp_ns"],
        ]
        if min(edges) < 0:
            raise ValueError("commands outside the episode clock")
        gaps.extend(edges)
    late = [g for g in gaps if g > period + 1]
    missed = sum(max(1, round(g * nominal / 1e9) - 1) for g in late)
    limit = cfg["deployment"]["min_sample_coverage"]
    expected = max(counts, row["inference_wall_samples"], row["expected_samples"])
    expired = Counter(s for c in selected for s in c["expired"])
    return dict(
        samples=len(ids),
        valid_samples=n,
        epoch=epoch,
        dropped_on_reset=len(resets[epoch - 1]["dropped"]) + len(resets[epoch - 2]["dropped"]),
        inferred=counts,
        missing_traces=counts - len(ids),
        watchdog_stops=len(selected) - counts,
        expired=dict(expired),
        incomplete_inputs=sum(not all(c["valid"]) for c in selected),
        command_intervals=intervals,
        sim_ns=sim,
        wall_ns=wall,
        sim_hz=intervals * 1e9 / sim if sim else None,
        wall_hz=intervals * 1e9 / wall if wall else None,
        max_gap_ns=max(gaps, default=0),
        late_intervals=len(late),
        missing_periods=missed,
        complete=bool(n / expected >= limit and row["sample_coverage"] >= limit),
        quantiles=quantiles,
    ), dict(delays)


def pool(episodes, delays, cfg):
    """Pool raw commands for each actor and world. Never average episode p95 values."""
    d = cfg["deployment"]
    if len(episodes) != d["latency"]["episodes"]:
        raise ValueError("incomplete latency block")
    n = sum(e["valid_samples"] for e in episodes)
    if n != len(delays.get("sensor_to_command", ())) or any(len(v) != n for v in delays.values()):
        raise ValueError("incomplete latency observations")
    complete = bool(n) and all(e["complete"] for e in episodes)
    metrics = percentiles(delays)
    ints = sum(e.get("command_intervals", 0) for e in episodes)
    sim = sum(e.get("sim_ns", 0) for e in episodes)
    wall = sum(e.get("wall_ns", 0) for e in episodes)
    missed = sum(e.get("missing_periods", 0) for e in episodes)
    target = d["frequency_hz"]
    hz = ints * 1e9 / sim if sim else None
    speed_ok = bool(complete and hz is not None and hz >= target and not missed)
    delay_ok = bool(
        complete
        and metrics
        and metrics["sensor_to_command"]["p95_ms"] < d["latency_p95_strict_max_ms"]
    )
    return dict(
        episodes=len(episodes),
        samples=sum(e["samples"] for e in episodes),
        valid_samples=sum(e["valid_samples"] for e in episodes),
        complete=complete,
        command_intervals=ints,
        sim_hz=hz,
        wall_hz=ints * 1e9 / wall if wall else None,
        missing_periods=missed,
        max_gap_ns=max((e.get("max_gap_ns", 0) for e in episodes), default=0),
        frequency_passed=speed_ok,
        latency_passed=delay_ok,
        quantiles=metrics,
        passed=speed_ok and delay_ok,
    )
