"""Independent reconstruction of each closed-loop sample and the paired failure decomposition."""

from collections import Counter, defaultdict

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import SPEED, STEER, fingerprint
from flytrack_v3.diagnostics import CONTACTS

from scripts.v3.circuit_io import read
from scripts.v3.odor_timing import CELLS, START, STOP
from scripts.v3.phase_common import MODELS, N, arms, numbers
from scripts.v3.phase_decision import bundle

MISSES = ("too_far", "other")
COLLISIONS = ("target", "wall", "both")
OUTCOMES = ("success", *COLLISIONS, *MISSES)


def verified_rows(root, model, block, cell, decision, *, rounded=None):
    folder, meta, info = bundle(root, model, block, cell, "closed")
    if meta["identity"] != decision["identity"][model] or meta["revision"] != decision["revision"]:
        raise ValueError("mixed weights or environments")
    labels = info["labels"]
    keys = arms(model, block)
    if labels != list(keys if block == "baseline" else (keys[-1], *keys[:-1])):
        raise ValueError("incorrect paired interventions")
    if (
        file_sha256(folder / "episodes.json") != info["episodes"]
        or file_sha256(folder / "timelines.npz") != info["timelines"]
        or not info["proof"]["paired"]
        or info["proof"]["decode_error"] > 2e-5
        or max(info["proof"]["max_separation_m"], info["proof"]["visible_gap_m"]) > 0.01
    ):
        raise ValueError("unverified intervention")
    rows = read(folder / "episodes.json")
    ids = numbers("closed", cell)
    if len(rows) != 2 * N * len(labels) or len(rows) != info["count"]:
        raise ValueError("partial panel")
    with np.load(folder / "timelines.npz", allow_pickle=False) as data:
        live, tracked, contact, dist = (data[k] for k in ("live", "tracked", "contact", "after_d"))
        if (
            any(v.shape != (len(rows), 1200) for v in (live, tracked, contact, dist))
            or dist.dtype != np.float64
            or not np.isfinite(dist).all()
        ):
            raise ValueError("bad timeline")
        if rounded is not None:
            changed = live & ((dist > 2) != (dist.astype(np.float32) > 2))
            for j, tick in np.argwhere(changed):
                row = rows[j]
                rounded.append(
                    dict(
                        model=model,
                        cell=cell,
                        scenario=row["scenario"],
                        arm=row["arm"],
                        seed=row["episode_seed"],
                        bin=int(tick),
                        distance=float(dist[j, tick]),
                        exported_float32=float(np.float32(dist[j, tick])),
                        collision=row["collision"],
                    )
                )
        for j, r in enumerate(rows):
            t = r["steps"]
            if (
                r["episode_seed"] != ids[j % N]
                or (r["world"], r["motion"]) != CELLS[cell]
                or r["arm"] != labels[j // (2 * N)]
                or r["scenario"] != ("occlusion" if j // N % 2 == 0 else "normal")
                or r["train_seed"] != 1
                or r["artifact_sha256"] != meta["identity"]["parameters"]["dynamics"]
                or r["commit"] != meta["revision"]
                or r["run_id"] != "mechanism"
            ):
                raise ValueError("episode identity mismatch")
            hits = int(tracked[j].sum())
            far = int((dist[j, :t] > 2).sum())
            code = int(contact[j, t - 1])
            label = (
                CONTACTS[code]
                if code
                else "success"
                if hits >= 960
                else "too_far"
                if far > 240
                else "other"
            )
            if (
                not 1 <= t <= 1200
                or not np.all(live[j, :t])
                or np.any(live[j, t:])
                or np.any(tracked[j, t:])
                or np.any(contact[j, : t - 1])
                or np.any(contact[j, t:])
                or CONTACTS[code] != r["contact"]
                or bool(code) != r["collision"]
                or (not code and t != 1200)
                or (label == "success") != r["success"]
                or label != r["outcome"]
                or hits != round(r["tracking_fraction"] * t)
                or far != t - round(r["within_distance_fraction"] * t)
                or np.any(tracked[j] & (dist[j] > 2))
                or int(tracked[j, START:STOP].sum()) != r["window_hits"]
            ):
                raise ValueError("incorrect outcome or censored success")
    return rows


def rates(rows):
    c = Counter(x["outcome"] for x in rows)
    if set(c) - set(OUTCOMES) or not rows:
        raise ValueError("unexpected outcome")
    return dict(
        n=len(rows),
        **{k: c[k] for k in OUTCOMES},
        contact=sum(c[k] for k in COLLISIONS),
        window_pct=100 * np.mean([r["window_hits"] for r in rows]) / 600,
        survived_entry=sum(r["valid_start"] for r in rows),
        mean_speed=float(np.mean([r["mean_speed_m_s"] for r in rows])),
    )


def index(rows):
    keyed = {(r["world"], r["motion"], r["scenario"], r["episode_seed"]): r for r in rows}
    if not rows or len(rows) != len(keyed):
        raise ValueError("incomplete or duplicated episode keys")
    return keyed


def transitions(before, after):
    a, b = index(before), index(after)
    if a.keys() != b.keys():
        raise ValueError("different scenarios")
    trans = Counter(a[k]["outcome"] + "->" + b[k]["outcome"] for k in a)
    changed = {
        metric: dict(
            gained=sum(not a[k][metric] and b[k][metric] for k in a),
            lost=sum(a[k][metric] and not b[k][metric] for k in a),
        )
        for metric in ("success", "collision")
    }
    return dict(n=len(a), transition=dict(sorted(trans.items())), **changed)


def matrix(root, decision):
    rounded = []
    data = {m: defaultdict(list) for m in MODELS}
    for model in MODELS:
        for cell in range(4):
            for block in ("baseline", "silence") if model == "bp" else ("baseline",):
                rows = verified_rows(root, model, block, cell, decision, rounded=rounded)
                for r in rows:
                    data[model][r["arm"]].append(r)
    total = sum(len(v) for g in data.values() for v in g.values())
    if total != 17920:
        raise ValueError("incomplete study")
    results = {}
    groups = {
        "all": range(4),
        "wind": [0, 1],
        "v1compat": [2, 3],
        **{str(k): [k] for k in range(4)},
    }
    for group, subset in groups.items():
        panel = {}
        for case in ("normal", "occlusion"):

            def select(model, arm, case=case, subset=subset):
                return [
                    r
                    for r in data[model][arm]
                    if r["scenario"] == case and CELLS.index((r["world"], r["motion"])) in subset
                ]

            tests = {}
            for model, sources in data.items():
                test = {}
                first = select(model, "intact")
                if len(first) != N * len(subset):
                    raise ValueError("miscount")
                for act in sources:
                    rows = select(model, act)
                    test[act] = dict(rates=rates(rows), paired=transitions(first, rows))
                    if act in ("sham", "silence_restore"):
                        a, b = index(first), index(rows)
                        for k, x in a.items():
                            if (
                                x["outcome"] != b[k]["outcome"]
                                or x["window_hits"] != b[k]["window_hits"]
                                or x["steps"] != b[k]["steps"]
                            ):
                                raise ValueError("inexact episode restoration")
                tests[model] = test
            tests["transfers"] = {
                x + "-" + y: transitions(select(x, "intact"), select(y, "intact"))
                for x, y in (("av", "ap"), ("ap", "a3"), ("ap", "bp"), ("bv", "bp"))
            }
            panel[case] = tests
        results[group] = panel
    return dict(rows=total, panels=results, legacy_distance_changes=rounded)


def check_actions(t):
    """Redo both latent transforms, the acceleration envelope and invalid-observation override."""
    active = t["live"] & (t["valid"] > 0.5).any(-1)
    u = t["command"]
    y = t["applied"]
    prev = np.zeros_like(y, dtype=np.float64)
    prev[:, 1:] = y[:, :-1]
    delta = np.array([0.05, 0.15])
    floor = np.array([0.0, -1.5])
    ceiling = np.array([0.5, 1.5])
    out = np.clip(np.clip(np.clip(u, floor, ceiling), prev - delta, prev + delta), floor, ceiling)
    np.testing.assert_array_equal(np.where(active[..., None], out, 0.0).astype(np.float32), y)
    z = t["latent"].astype(np.float64)
    pred = np.stack(
        (0.5 / (1 + np.exp(-np.clip(z[:, :, 0], -100, 100))), 1.5 * np.tanh(z[:, :, 1])), axis=-1
    )
    np.testing.assert_allclose(pred[t["live"]], u[t["live"]], rtol=0, atol=2e-6)
    return active


def trace(root, model, cell, *, full=False):
    path, _, info = bundle(root, model, "baseline", cell, "closed")
    if file_sha256(path / "reference.npz") != info["trace"]:
        raise ValueError("incorrect trace")
    with np.load(path / "reference.npz", allow_pickle=False) as raw:
        d = {k: raw[k] for k in raw.files}
    if fingerprint({k: torch.from_numpy(v) for k, v in d.items()}) != info["proof"]["reference"]:
        raise ValueError("incorrect frozen reference")
    d["active"] = check_actions(d)
    if full:
        return read(path / "episodes.json")[: 2 * N], d
    rows = read(path / "episodes.json")[:N]
    return rows, {k: v[:N, START:STOP] for k, v in d.items()}


def speed_parts(d, weights, bodies):
    norm = (d["x"].astype(float) - weights["readout.rate_mean"].numpy()) / weights[
        "readout.rate_scale"
    ].numpy()
    terms = {}
    for i, label in enumerate(SPEED):
        ids = [bodies.index(body) for body in STEER[label]]
        terms[label] = norm[:, :, ids].sum(2) * float(weights["readout.speed_weight"][i])
    total = sum(terms.values()) + float(weights["readout.speed_bias"])
    np.testing.assert_allclose(total[d["live"]], d["latent"][:, :, 0][d["live"]], atol=2e-5, rtol=0)
    return terms


def first_true(mask, length=5):
    """First onset with a full run, not the confirmation bin."""
    if len(mask) < length:
        return None
    detected = np.convolve(mask.astype(int), np.ones(length, dtype=int), "valid") == length
    return int(detected.argmax()) if detected.any() else None


def escapes(d):
    n = int(d["live"].sum())
    if d["live"][n:].any():
        raise ValueError("discontinuous exposure")
    off = np.abs(d["bearing"][:n]) > np.pi / 4
    turn = first_true(off)
    far = first_true(d["d"][:n] > 2.0)
    recovery = None
    if turn is None:
        status = "no_exit"
    else:
        back = first_true(~off[turn : turn + 80])
        if back is not None:
            recovery = (back + 5) * 0.05
            status = "recovered"
        elif n - turn >= 80:
            status = "unrecovered"
        else:
            status = "censored"
    order = (
        "neither"
        if turn is None and far is None
        else "turn_first"
        if far is None or turn is not None and turn < far
        else "range_first"
        if turn is None or far < turn
        else "same"
    )
    return dict(
        steps=n, exit_bin=turn, range_bin=far, recovery_s=recovery, status=status, order=order
    )


def states(d):
    b = d["bearing"]
    v, w = d["command"].T
    y, z = d["applied"].T
    ok = d["active"]
    detectable = d["valid"][:, 2] > 0.5
    lost = detectable & (d["odor"].astype(float).max(-1) <= 1e-3)
    aligned = np.abs(b) <= np.pi / 4
    far = (d["d"] >= 1.2) & (d["d"] <= 2) & aligned
    masks = dict(
        all=ok,
        far=far,
        lost=lost,
        far_lost=far & lost,
        far_detect=far & detectable & ~lost,
        closing=(d["d"] <= 0.65) & (d["closing"] > 0),
        near=d["d"] <= 0.65,
        pursuit=far & (d["outward"] > 0),
        off=~aligned,
    )
    metrics = dict(
        speed=v,
        turn=w,
        applied=y,
        applied_turn=z,
        angle_deg=np.rad2deg(np.abs(b)),
        radial=y * np.cos(b),
        target=d["outward"],
        correct_turn=np.sign(b) * z,
        range_m=d["d"],
        speed_saturated=(v <= 0.025) | (v >= 0.475),
        turn_saturated=np.abs(w) >= 1.425,
        speed_limited=np.abs(v - y) > 1e-6,
        turn_limited=np.abs(w - z) > 1e-6,
        near_low=v <= 0.025,
        near_high=v >= 0.475,
        odor_lost=lost,
        latent=d["latent"][:, 0],
        DNp09=d["DNp09"],
        DNb05=d["DNb05"],
    )
    return {key: m & ok for key, m in masks.items()}, metrics


def radial_parts(a, b):
    """Exact symmetric decomposition of the commanded change in line-of-sight velocity."""
    v0, v1 = a["applied"][:, 0].astype(float), b["applied"][:, 0].astype(float)
    c0, c1 = np.cos(a["bearing"].astype(float)), np.cos(b["bearing"].astype(float))
    speed = (v1 - v0) * (c1 + c0) * 0.5
    heading = (c1 - c0) * (v1 + v0) * 0.5
    target = a["outward"].astype(float) - b["outward"].astype(float)
    net = (v1 * c1 - b["outward"]) - (v0 * c0 - a["outward"])
    np.testing.assert_allclose(speed + heading + target, net, atol=1e-10, rtol=0)
    return dict(speed=speed, heading=heading, target=target, net=net)


def averages(stats, mask):
    return (
        {k: float(v[mask].mean(dtype=np.float64)) for k, v in stats.items()} if np.any(mask) else {}
    )


def comparison(a, b, rows):
    events = {k: escapes(d) for k, d in [("ap", a), ("a3", b)]}
    lm, lv = states(a)
    rm, rv = states(b)
    parts = radial_parts(a, b)
    paired = {}
    overlap = lm["all"] & rm["all"]
    stop = min(
        (x for v in events.values() for x in (v["exit_bin"], v["range_bin"]) if x is not None),
        default=None,
    )
    if stop is not None:
        before = (np.arange(len(overlap)) < stop) & (np.arange(len(overlap)) >= stop - 20) & overlap
    else:
        before = np.zeros_like(overlap)
    lm["prior"] = rm["prior"] = before
    for k in lm:
        both = lm[k] & rm[k]
        paired[k] = dict(
            n=int(both.sum()),
            ap=averages(lv, both),
            a3=averages(rv, both),
            radial=averages(parts, both),
            counts=[int((overlap & m).sum()) for m in (lm[k], rm[k])],
        )
    return dict(
        events=events,
        paired=paired,
        seed=rows[0]["episode_seed"],
        world=rows[0]["world"],
        motion=rows[0]["motion"],
        ap=rows[0]["outcome"],
        a3=rows[1]["outcome"],
    )


def subset(name, r):
    a, b = r["ap"], r["a3"]
    if name == "all":
        return True
    if name == "lost":
        return a == "success" and b != "success"
    if name == "rescued":
        return a != "success" and b == "success"
    if name == "far_both":
        return a == b == "too_far"
    if name == "success_both":
        return a == b == "success"
    if name == "new_far":
        return a != "too_far" and b == "too_far"
    if name == "escaped_far":
        return a == "too_far" and b != "too_far"

    def hit(x, k):
        return x == k or k == "contact" and x in COLLISIONS

    x, y = name.split("->")
    return hit(a, x) and hit(b, y)


def pool(group):
    report = dict(n=len(group), events={}, paired={})
    if not group:
        return report
    for m in ("ap", "a3"):
        events = [r["events"][m] for r in group]
        complete = [r["recovery_s"] for r in events if r["status"] == "recovered"]
        report["events"][m] = dict(
            status=dict(Counter(r["status"] for r in events)),
            order=dict(Counter(r["order"] for r in events)),
            median_s=float(np.median(complete)) if complete else None,
            exposed=sum(r["steps"] > 0 for r in events),
        )
        if "visible" in events[0]:
            report["events"][m]["post"] = summarize_outside(events)
            report["events"][m]["sensitivity"] = sensitivity(group, m)
    for k in group[0]["paired"]:
        rows = [r["paired"][k] for r in group]
        good = [r for r in rows if r["n"] > 0]
        agg = dict(
            pairs=len(good),
            bins=sum(r["n"] for r in rows),
            individual=np.sum([r["counts"] for r in rows], 0).tolist(),
        )
        if good:
            for m in ("ap", "a3", "radial"):
                agg[m] = {v: float(np.mean([r[m][v] for r in good])) for v in good[0][m]}
            agg["slower"] = sum(r["a3"]["applied"] < r["ap"]["applied"] for r in good)
            agg["greater_heading_cost"] = sum(
                r["radial"]["heading"] < min(0, r["radial"]["speed"]) for r in good
            )
            agg["greater_speed_cost"] = sum(
                r["radial"]["speed"] < min(0, r["radial"]["heading"]) for r in good
            )
        report["paired"][k] = agg
    return report


def post_window(series, j, row):
    # After the window, use the separate simulator definition of recovery.
    after = slice(STOP, STOP + 80)
    active = series["active"][j, after]
    valid = int(active.sum())
    end = row["event_step"]
    rec = row["reacquisition_time_s"]
    far = (series["after_d"][j] > 2) & series["live"][j]
    if row["outcome"] == "too_far" and (not far[end] or int(far[: end + 1].sum()) != 241):
        raise ValueError("incorrect distance failure time")
    return dict(
        event=(
            "none"
            if end is None
            else "before"
            if end < START
            else "inside"
            if end < STOP
            else "after"
        ),
        beyond_in_window=int(far[START:STOP].sum()),
        beyond_after=int(far[STOP:].sum()),
        alive=valid,
        post_speed=float(series["applied"][j, after, 0][active].mean()) if valid else None,
        regained=bool(rec is not None and rec <= 4),
        visible_censored=row["reacquisition_censored"],
    )


def summarize_outside(rows):
    data = [x["visible"] for x in rows]
    exposed = [x for x in data if x["alive"]]
    return dict(
        n=len(rows),
        event=dict(Counter(x["event"] for x in data)),
        exposed=len(exposed),
        four_s=sum(x["regained"] for x in exposed),
        censored=sum(x["visible_censored"] is True for x in exposed),
        mean_speed=float(np.mean([x["post_speed"] for x in exposed])) if exposed else None,
        beyond_in_window=float(np.mean([x["beyond_in_window"] for x in data])),
        beyond_after=float(np.mean([x["beyond_after"] for x in data])),
    )


def sensitivity(group, model):
    return {
        k: dict(Counter(r["sensitivity"][model][k] for r in group))
        for k in group[0]["sensitivity"][model]
    }


def comparisons(root, weights, bodies):
    episodes = []
    for i in range(4):
        a0, full_a = trace(root, "ap", i, full=True)
        b0, full_b = trace(root, "a3", i, full=True)
        a0, b0 = a0[:N], b0[:N]
        a, b = ({key: val[:N, START:STOP] for key, val in t.items()} for t in (full_a, full_b))
        for t in (a, b):
            t.update(speed_parts(t, weights, bodies))
        if index(a0).keys() != index(b0).keys():
            raise ValueError("unpaired trials")
        effects = {}
        for m in ("ap", "a3"):
            rows = read(root / f"{m}-baseline-{i}-closed/episodes.json")
            effects[m] = {
                (r["episode_seed"], r["arm"]): r["outcome"]
                for r in rows
                if r["scenario"] == "occlusion"
            }
        for j in range(N):
            if a0[j]["episode_seed"] != b0[j]["episode_seed"]:
                raise ValueError("sequence drift")
            case = comparison(
                {k: v[j] for k, v in a.items()}, {k: v[j] for k, v in b.items()}, [a0[j], b0[j]]
            )
            for m, t, row in (("ap", full_a, a0[j]), ("a3", full_b, b0[j])):
                case["events"][m]["visible"] = post_window(t, j, row)
            case["sensitivity"] = {
                m: {
                    key: effects[m][case["seed"], key]
                    for key in arms(m, "baseline")
                    if key != "sham"
                }
                for m in ("ap", "a3")
            }
            episodes.append(case)
    groups = (
        "all",
        "lost",
        "rescued",
        "new_far",
        "escaped_far",
        "far_both",
        "success_both",
        "success->too_far",
        "too_far->success",
        "success->contact",
        "contact->success",
        "contact->too_far",
        "too_far->contact",
        "success->other",
        "other->success",
        "other->too_far",
        "too_far->other",
    )
    summary = {}
    for w in ("all", "wind", "v1compat"):
        summary[w] = {
            k: pool([r for r in episodes if (w == "all" or r["world"] == w) and subset(k, r)])
            for k in groups
        }
    return episodes, summary
