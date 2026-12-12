"""Independent checks of the episode bitmaps and the pre-registered secondary tests."""

import math
from collections import Counter, defaultdict
from dataclasses import asdict
from statistics import mean

from flytrack_v2.eval.runner import pooled_slope
from flytrack_v2.eval.stats import gate_passes, holm, paired_comparison

from .diagnostics import phase


def _finite(value):
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def _check_rate(value, count, n):
    if not n:
        if value is not None:
            raise ValueError("empty phase must not have a tracking rate")
    elif value is None or not math.isclose(value, count / n, abs_tol=1e-6):
        raise ValueError("tracking rate disagrees with the bitmap")


def validate_trace(row, protocol):
    """Recount tracking and all phases from packed bits, independently of the GPU runner."""
    if not _finite(row):
        raise ValueError("non-finite record")
    dt = protocol["dt_s"]
    total = round(protocol["episode_seconds"] / dt)
    steps = row["steps"]
    end = row["end_s"]
    hit = row["collision"]
    hidden = row["scenario"] == "occlusion"
    if (
        type(steps) is not int
        or not 1 <= steps <= total
        or type(hit) is not bool
        or type(row["success"]) is not bool
        or (not hit and steps != total)
        or not (steps - 1) * dt - 1e-7 < end <= steps * dt + 1e-7
        or (not hit and not math.isclose(end, steps * dt, abs_tol=1e-7))
    ):
        raise ValueError("invalid termination")
    packed = bytes.fromhex(row["tracked_bits"])
    bits = int.from_bytes(packed, "little")
    if len(packed) != (total + 7) // 8 or bits >> steps:
        raise ValueError("nonzero padding or truncated bitmap")
    tracked = bits.bit_count()
    _check_rate(row["tracking_fraction"], tracked, steps)
    if row["success"] != (not hit and tracked / steps >= protocol["success_rule"]["fraction"]):
        raise ValueError("invalid success rule")
    offset = 0
    for part in ("before", "during", "gap", "after"):
        n = row[part + "_steps"]
        if n != int(n) or n < 0 or n + offset > steps:
            raise ValueError("invalid phase length")
        n = int(n)
        _check_rate(
            row[part + "_tracking_fraction"], ((bits >> offset) & ((1 << n) - 1)).bit_count(), n
        )
        offset += n
    if offset != steps:
        raise ValueError("incomplete phase partition")
    if hidden:
        # This diagnostic counts the nominal post-step interval [8,38) and
        # zeros the tail after termination. E1 uses the simulator flag instead.
        start, stop = [round(t / dt) - 1 for t in protocol["occlusion_s"]]
        _check_rate(
            row["fixed_window_tracking"],
            ((bits >> start) & ((1 << (stop - start)) - 1)).bit_count(),
            stop - start,
        )
        if row["survived_occlusion"] != (end >= protocol["occlusion_s"][1]):
            raise ValueError("inconsistent survival")
    elif (
        row["fixed_window_tracking"] is not None
        or row["during_steps"]
        or row["before_steps"] != steps
    ):
        raise ValueError("unexpected occlusion phase")
    if row["n"] != steps - 1 or not 0 <= row["aligned_n"] <= row["n"]:
        raise ValueError("wrong speed sample count")
    for prefix in ("", "aligned_"):
        if row[prefix + "sxx"] < -1e-6:
            raise ValueError("negative within-episode spread")
    if row["contact"] not in ("none", "target", "wall", "both") or hit != (
        row["contact"] != "none"
    ):
        raise ValueError("invalid contact")
    expected_phase = (phase(end) if hidden else "visible") if hit else None
    if row["contact_phase"] != expected_phase or hit != ("precontact" in row):
        raise ValueError("inconsistent contact diagnostics")
    if hit:
        trace = row["precontact"]
        keys = {"time", "d", "bearing", "closing", "outward", "command", "applied", "valid"}
        if set(trace) != keys or {len(v) for v in trace.values()} != {min(20, steps)}:
            raise ValueError("incomplete contact history")
        times = trace["time"]
        if times[-1] != end or any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("invalid terminal timestamps")
        if any(len(v) != 4 or not set(v) <= {0, 1} for v in trace["valid"]):
            raise ValueError("bad contact sensor mask")
        for key in ("command", "applied"):
            if any(
                not -1e-6 <= speed <= 0.500001 or abs(turn) > 1.500001 for speed, turn in trace[key]
            ):
                raise ValueError("action out of bounds")
    return tracked


def descriptive(rows):
    """Report competing failures and censoring alongside the success endpoint."""
    n = len(rows)
    if not n:
        raise ValueError("empty cell")
    counts = Counter(r["contact"] for r in rows)
    phase_counts = Counter(r["contact_phase"] for r in rows if r["collision"])
    result = dict(
        episodes=n,
        success=sum(r["success"] for r in rows),
        collision=n - counts["none"],
        contact=dict(counts),
        contact_phase=dict(phase_counts),
        tracking=mean(r["tracking_fraction"] for r in rows),
    )
    result["success_rate"] = result["success"] / n
    result["collision_rate"] = result["collision"] / n
    result["miss_without_hit"] = n - result["success"] - result["collision"]
    if all(r["scenario"] == "occlusion" for r in rows):
        known = [r for r in rows if r["reacquisition_censored"] is not None]
        result.update(
            ended_before_reacquisition_window=n - len(known),
            reacquisition_censored=sum(bool(r["reacquisition_censored"]) for r in known),
            fixed_window=mean(r["fixed_window_tracking"] for r in rows),
        )
        result["restricted_reacquisition_s"] = (
            mean(22.0 if r["reacquisition_censored"] else r["reacquisition_time_s"] for r in known)
            if known
            else None
        )
        for part in ("before", "during", "gap", "after"):
            values = [
                r[part + "_tracking_fraction"]
                for r in rows
                if r[part + "_tracking_fraction"] is not None
            ]
            result[part] = dict(observed=len(values), rate=mean(values) if values else None)
    return result


def compare_family(cfg, kind, baseline, alternatives):
    st = cfg["statistics"]
    if list(alternatives) != st["families"][kind]:
        raise ValueError("unregistered family")
    tests = [
        paired_comparison(
            name,
            baseline,
            other,
            "superiority",
            draws=st["bootstrap_resamples"],
            confidence=st["confidence"],
        )
        for name, other in alternatives.items()
    ]
    return {r.name: {**asdict(r), "significant": gate_passes(r)} for r in holm(tests, st["alpha"])}


def _pair(rows, protocol, variant, scen, groups, worlds):
    seeds = protocol["train_seeds"]
    expected = protocol["episodes_per_cell"] * len(worlds) * len(protocol["motions"])
    pairs = defaultdict(dict)
    for r in rows:
        if r["variant"] != variant or r["scenario"] != scen or r["world"] not in worlds:
            continue
        name = r["analysis"]
        if name not in groups:
            continue
        key = (r["train_seed"], r["world"], r["motion"], r["episode_seed"])
        if name in pairs[key]:
            raise ValueError("repeated paired row")
        pairs[key][name] = r
    if Counter(k[0] for k in pairs) != {s: expected for s in seeds}:
        raise ValueError("missing paired episodes")
    for (s, _w, m, e), block in pairs.items():
        start = protocol["episode_seeds"]["formal"] + s * protocol["episode_seeds"]["stride"]
        if (
            set(block) != set(groups)
            or m not in protocol["motions"]
            or not start <= e < start + protocol["episodes_per_cell"]
            or len({r["artifact_sha256"] for r in block.values()}) != 1
        ):
            raise ValueError("invalid pairing")
    return pairs


def attribution(rows, protocol, variant, gb_pass):
    names = protocol["statistics"]["families"]["attribution"]
    groups = ["main", *names]
    pairs = _pair(rows, protocol, variant, "occlusion", groups, ["wind"])
    missing = 0
    errors = []
    means = {k: defaultdict(list) for k in groups}
    fixed = {k: defaultdict(list) for k in groups}
    lengths = Counter()
    for (seed, _, _, _), block in pairs.items():
        base = block["main"]
        for k, r in block.items():
            if k != "main" and r["onset_xy"] is not None and base["onset_xy"] is not None:
                errors.append(math.dist(base["onset_xy"], r["onset_xy"]))
            if r["during_tracking_fraction"] is None:
                missing += 1
            else:
                means[k][seed].append(r["during_tracking_fraction"])
            fixed[k][seed].append(r["fixed_window_tracking"])
            lengths[int(r["during_steps"])] += 1
    limit = protocol["gates"]["E1"]["max_onset_error_m"]
    over = sum(v > limit for v in errors)
    eligible = len(errors) == len(pairs) * len(names) and not missing and not over
    sample = {k: {s: mean(xs) for s, xs in d.items()} for k, d in means.items()}
    tests = (
        compare_family(protocol, "attribution", sample["main"], {k: sample[k] for k in names})
        if eligible
        else {}
    )
    descriptive_only = variant != protocol["formal"]["directional_variant"]
    return dict(
        variant=variant,
        descriptive_only=descriptive_only,
        pairs=len(pairs) * len(names),
        matched=len(errors),
        max_onset_error_m=max(errors, default=None),
        over_limit=over,
        missing_measurements=missing,
        eligible=eligible,
        observed_steps=dict(lengths),
        during=sample,
        fixed_window={k: {s: mean(xs) for s, xs in d.items()} for k, d in fixed.items()},
        tests=tests,
        meets_gate=None
        if descriptive_only
        else bool(eligible and gb_pass and any(t["significant"] for t in tests.values())),
    )


def speed_test(rows, protocol):
    pairs = _pair(rows, protocol, "VO3", "normal", ["main", "speed_clamp"], protocol["worlds"])
    samples = {}
    for seed in protocol["train_seeds"]:
        blocks = [b for key, b in pairs.items() if key[0] == seed]
        base = [b["main"] for b in blocks]
        samples[seed] = dict(
            aligned=pooled_slope(base),
            all_steps=pooled_slope(base, prefix=""),
            normal=mean(r["success"] for r in base),
            speed_clamp=mean(b["speed_clamp"]["success"] for b in blocks),
        )
    positive = sum(d["aligned"] is not None and d["aligned"] > 0 for d in samples.values())
    tests = compare_family(
        protocol,
        "speed",
        {s: d["normal"] for s, d in samples.items()},
        {"speed_clamp": {s: d["speed_clamp"] for s, d in samples.items()}},
    )
    passed = (
        positive >= protocol["gates"]["A3"]["min_positive_slopes"]
        and tests["speed_clamp"]["significant"]
    )
    return dict(samples=samples, positive=positive, tests=tests, meets_gate=bool(passed))
