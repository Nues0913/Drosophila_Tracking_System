"""Recompute Step 2 behavior, fixed-DN controls and paired development comparisons on CPU."""

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import SPEED, STEER, load_circuit
from flytrack_v3.diagnostics import CONTACTS

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_compare import (
    CONDITIONS,
    compare,
    development_targets,
    load_grid,
    offset_sensitivity,
    paired,
    range_outcome,
    validate,
)
from scripts.v3.circuit_io import read, write_new
from scripts.v3.heading_braking import evaluate as matched_events
from scripts.v3.heading_braking import summarize as matched_kinematics
from scripts.v3.odor_timing import CELLS, START, STOP
from scripts.v3.phase_pairs import check_actions, escapes, speed_parts, states
from scripts.v3.phase_probe import PAIRS
from scripts.v3.phase_response import response
from scripts.v3.step2_eval import MODELS, ORIGINAL, PANELS, N, check_arm

LABELS = ("success", "target", "wall", "both", "too_far", "other_miss")
REPS = 10000
SEED = 20261215


def require(condition, message):
    if not condition:
        raise ValueError(message)


def label(r):
    event = range_outcome(r)[0]
    if event == "contact":
        event = r["contact"]
        require(event in ("target", "wall", "both"), "invalid contact")
    return event


def rate(x):
    return float(np.mean(x, dtype=np.float64)) if len(x) else None


def dn_replay(p, t):
    """Reconstruct the two pre-activation outputs from all ten named DNs."""
    r = p.readout
    ids = p.graph.node_ids[r.node_indices.cpu().numpy()].tolist()
    a = (t["x"].astype(float) - r.rate_mean.numpy()) / r.rate_scale.numpy()
    shape = a.shape[:-1]
    turn = np.full(shape, float(r.turn_bias))
    speed = np.full(shape, float(r.speed_bias))
    for name, (left, right) in STEER.items():
        lft, rgt = a[..., ids.index(left)], a[..., ids.index(right)]
        turn += (lft - rgt) * float(r.steer_weight[r.steer_types.index(name)])
        if name in SPEED:
            speed += (lft + rgt) * float(r.speed_weight[r.speed_types.index(name)])
    t["latent"] = np.stack((speed, turn), -1)
    t["active"] = check_actions(t)
    t.update(speed_parts(t, p.state_dict(), ids))
    return ids


def episode_summary(records):
    """Same denominator for each complete scene, including episodes terminated by contact."""
    n = len(records)
    require(n > 0, "empty scene")
    counts = Counter(x["outcome"] for x in records)
    result = dict(
        n=n, collision=sum(int(r["collision"]) for r in records), **{k: counts[k] for k in LABELS}
    )
    require(
        result["collision"] == sum(counts[k] for k in ("target", "wall", "both"))
        and sum(result[k] for k in LABELS) == n,
        "outcome mismatch",
    )
    for k in ("tracking_live", "tracking_1200", "tracking_600", "recorder_600"):
        result[k] = rate([x[k] for x in records if x.get(k) is not None])
    return result


def angle_summary(events):
    statuses = Counter(x["status"] for x in events)
    # A heading excursion with no range exit does not establish temporal order.
    order = Counter()
    delays = []
    for x in events:
        start, end = x["exit_bin"], x["range_bin"]
        if start is not None and end is not None:
            order["turn_first" if start < end else "range_first" if start > end else "same"] += 1
            delays.append((end - start) * 0.05)
        elif start is not None:
            order["turn_only"] += 1
        elif end is not None:
            order["range_only"] += 1
        else:
            order["neither"] += 1
    return dict(
        n=len(events),
        deviated=len(events) - statuses["no_exit"],
        returned=statuses["recovered"],
        observed=statuses["recovered"] + statuses["unrecovered"],
        censored=statuses["censored"],
        order=dict(order),
        both_observed=len(delays),
        median_heading_lead_s=float(np.median(delays)) if delays else None,
        recovery_mean_s=rate([x["recovery_s"] for x in events if x["recovery_s"] is not None]),
    )


def visible_summary(rows):
    # The world checks the post-physics bearing at 38.0 s, even on a terminal step.
    # Having another visible action is a separate question from entering the metric.
    for r in rows:
        require(
            (r["regained_s"] is not None) == (r["reacquisition_censored"] is False),
            "invalid reacquisition sentinel",
        )
    vals = [r["regained_s"] for r in rows if r["regained_s"] is not None]
    return dict(
        n=len(rows),
        eligible=sum(r["reacquisition_censored"] is not None for r in rows),
        ended_at_boundary=sum(
            r["steps"] == STOP and r["reacquisition_censored"] is not None for r in rows
        ),
        aligned_at_boundary=sum(s == 0 for s in vals),
        observed=len(vals),
        censored=sum(r["reacquisition_censored"] is True for r in rows),
        missing=sum(r["reacquisition_censored"] is None for r in rows),
        regained4=sum(s <= 4 for s in vals),
        mean_s=rate(vals),
    )


def check_trace(rows, t):
    """Validate post-physics and decision-aligned windows separately."""
    n = len(rows)
    require(
        t["x"].shape == (n, 1200, 10) and t["odor"].shape == (n, 1200, 2), "invalid trace panel"
    )
    require(all(np.isfinite(v).all() for v in t.values()), "nonfinite trace")
    steps = np.array([r["steps"] for r in rows])
    live = np.arange(1200)[None, :] < steps[:, None]
    require(
        np.array_equal(live, t["live"]) and not np.any(t["tracked"] & ~live), "resurrected episode"
    )
    require(
        (t["end"].sum(1) == 1).all() and np.array_equal(t["end"].argmax(1) + 1, steps),
        "incomplete episode",
    )
    for j, r in enumerate(rows):
        nstep = r["steps"]
        require(
            r["contact"] == CONTACTS[int(t["contact"][j, nstep - 1])]
            and r["collision"] == bool(t["collision"][j, nstep - 1]),
            "trace contact disagreement",
        )
        require(
            int(t["collision"][j].sum()) == int(r["collision"])
            and abs(t["tracked"][j].sum() / nstep - r["tracking_fraction"]) < 1e-6,
            "trace counts",
        )
        if r["scenario"] == "occlusion":
            require(
                t["tracked"][j, START - 1 : STOP - 1].sum()
                == round(r["fixed_window_tracking"] * 600),
                "original recorder times",
            )
    return steps


def summarize_traces(p, rows, t):
    check_trace(rows, t)
    dn_replay(p, t)
    full = []
    measured = []
    for j, r in enumerate(rows):
        hit = t["tracked"][j]
        item = dict(
            world=r["world"],
            scenario=r["scenario"],
            motion=r["motion"],
            seed=r["episode_seed"],
            steps=r["steps"],
            outcome=label(r),
            collision=r["collision"],
            tracking_live=r["tracking_fraction"],
            tracking_1200=float(hit.sum() / 1200),
        )
        if r["scenario"] == "occlusion":
            event = {k: v[j, START:STOP] for k, v in t.items()}
            one = escapes(event)
            masks, metrics = states(event)
            item.update(
                tracking_600=float(hit[START:STOP].sum() / 600),
                recorder_600=r["fixed_window_tracking"],
                event=one,
                post_occlusion_action=r["steps"] > STOP,
                regained_s=r["reacquisition_time_s"],
                reacquisition_censored=r["reacquisition_censored"],
                contact_phase=r["contact_phase"],
            )
            # Preserve each episode's denominator and each direction of a paired change.
            measured.append(
                {
                    key: dict(n=int(mask.sum()), **{k: rate(v[mask]) for k, v in metrics.items()})
                    for key, mask in masks.items()
                }
            )
        full.append(item)
    return full, measured


def metrics(rows, measures, matched):
    occ = [r for r in rows if r["scenario"] == "occlusion"]
    require(len(occ) == len(measures) == len(matched), "scope mismatch")
    behavior = {}
    for key in measures[0]:
        valid = [r[key] for r in measures if r[key]["n"]]
        means = {k: rate([row[k] for row in valid]) for k in measures[0][key] if k != "n"}
        behavior[key] = dict(episodes=len(valid), steps=sum(row["n"] for row in valid), **means)
    obs = [r["event"] for r in matched if r["event"]["deviation"] is not None]
    by_outcome = {k: angle_summary([r["event"] for r in occ if r["outcome"] == k]) for k in LABELS}
    return dict(
        scenarios={c: episode_summary([r for r in rows if r["scenario"] == c]) for c in CONDITIONS},
        visible=visible_summary(occ),
        angle=angle_summary([r["event"] for r in occ]),
        by_outcome=by_outcome,
        matched=matched_kinematics(matched),
        matched4=dict(
            deviated=len(obs),
            observed=sum(r["recovered4"] is not None for r in obs),
            returned=sum(r["recovered4"] is True for r in obs),
            censored=sum(r["recovered4"] is None for r in obs),
        ),
        activity=behavior,
    )


def plan_resampling(seed=SEED):
    """Common sample indices across models, conditions and both worlds within motion."""
    rng = np.random.default_rng(seed)
    return {
        motion: rng.multinomial(N, np.full(N, 1 / N), size=REPS).astype(float)
        for motion in ("curved", "wander")
    }


def intervals(rows_a, rows_b, plan):
    """Use the same set of physical scenes for each paired pp difference."""

    def keyed(rows):
        idx = {(v["world"], v["motion"], v["scenario"], v["seed"]): v for v in rows}
        require(len(idx) == len(rows), "duplicate scene")
        return idx

    a, b = keyed(rows_a), keyed(rows_b)
    require(a.keys() == b.keys(), "pairing failure")

    def vector(r):
        return np.array(
            [
                r["outcome"] == "success",
                r["collision"],
                r["outcome"] == "target",
                r["outcome"] == "wall",
                r["outcome"] == "too_far",
                r["tracking_1200"],
                r["tracking_600"],
            ]
        )

    def bounds(mean, samples):
        left, right = np.quantile(samples, [0.025, 0.975], axis=0)
        return {
            k: dict(delta_pp=float(100 * v), lower_pp=float(100 * low), upper_pp=float(100 * r))
            for k, v, low, r in zip(
                (
                    "success",
                    "collision",
                    "target",
                    "wall",
                    "too_far",
                    "tracking_1200",
                    "tracking_600",
                ),
                mean,
                left,
                right,
                strict=True,
            )
        }

    out = {}
    shared = None
    for world in sorted({k[0] for k in a}):
        expected = []
        resamples = []
        transitions = []
        for motion in ("curved", "wander"):
            keys = sorted(k for k in a if k[:3] == (world, motion, "occlusion"))
            ids = [k[3] for k in keys]
            if shared is None:
                shared = ids
            require(len(keys) == N and ids == shared, "unmatched scene blocks")
            changes = np.stack([vector(b[k]) - vector(a[k]) for k in keys])
            expected.append(changes.mean(0))
            resamples.append(plan[motion] @ changes / N)
            for k in keys:
                old, new = a[k], b[k]
                transitions.append((old, new))
        changes = Counter(x["outcome"] + "->" + y["outcome"] for x, y in transitions)
        orders = {}
        for direction in ("new", "rescued"):
            events = [
                y["event"]
                for x, y in (
                    transitions if direction == "new" else [(z, x) for x, z in transitions]
                )
                if x["outcome"] != "too_far" and y["outcome"] == "too_far"
            ]
            orders[direction] = angle_summary(events)
        out[world] = dict(
            occlusion=bounds(np.mean(expected, axis=0), np.mean(resamples, axis=0)),
            transitions=dict(sorted(changes.items())),
            too_far_transfers=orders,
        )
    return out


def stimulus(p, archive, cell):
    meta = json.loads(archive.read(f"stimulus-{cell}/result.json"))
    require(
        meta["cell"] == cell
        and tuple(meta["pairs"]) == PAIRS
        and (meta["world"], meta["motion"]) == CELLS[cell],
        "stimulus layout",
    )
    data = archive.read(f"stimulus-{cell}/probe.npz")
    require(hashlib.sha256(data).hexdigest() == meta["archive"], "stimulus hash")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        cmd = z["command"]
        latent = z["latent"]
        rates = z["dn"]
        hold = z["intact_hold"]
        require(cmd.shape == (len(PAIRS), N, 60, 2, 2) and np.isfinite(cmd).all(), "stimulus size")
        ids = p.graph.node_ids[p.readout.node_indices.cpu().numpy()].tolist()
        np.testing.assert_array_equal(
            cmd[PAIRS.index("placebo"), :, :, 0], cmd[PAIRS.index("placebo"), :, :, 1]
        )
        measures = {}
        for name, pair, side in [
            ("strong", "strength", 0),
            ("weak", "strength", 1),
            ("matched", "placebo", 0),
            ("closing", "motion", 0),
            ("outward", "motion", 1),
        ]:
            j = PAIRS.index(pair)
            parts = speed_parts(
                dict(
                    x=rates[j, :, :, side],
                    latent=latent[j, :, :, side],
                    live=np.ones((N, 60), bool),
                ),
                p.state_dict(),
                ids,
            )
            v = cmd[j, :, :, side, 0].astype(float)
            measures[name] = dict(
                speed=float(v.mean()),
                last=float(v[:, -1].mean()),
                **{k: float(a.mean()) for k, a in parts.items()},
            )
        measures["gap"] = {
            key: measures["weak"][key] - measures["strong"][key] for key in measures["weak"]
        }
        measures["motion_gap"] = {
            key: measures["outward"][key] - measures["closing"][key] for key in measures["closing"]
        }
        measures["no_odor"] = dict(
            first4=float(hold[:, :, :80, 0].mean(dtype=float)),
            late=float(hold[:, :, 160:, 0].mean(dtype=float)),
        )
        timing = {}
        for j, name in enumerate(PAIRS):
            c = cmd[j, :, :, 0] - cmd[j, :, :, 1]
            timing[name] = {}
            for i, key in enumerate(("speed", "turn")):
                v = response(c[:, :, i], (0.001, 0.01)[i])
                timing[name][key] = {
                    k: v[k]
                    for k in ("median_s", "observed", "mean_peak", "mean_last", "mean_abs_last")
                }
        return dict(
            stimulus=meta["stimulus"],
            world=meta["world"],
            motion=meta["motion"],
            seeds=meta["seeds"],
            responses=measures,
            timing=timing,
        )


def verify_receipt(root, k, *, full=True):
    receipt = read(root / "receipts/raw" / (k + ".zip.json"))
    path = root / "raw" / (k + ".zip")
    require(
        path.stat().st_size == receipt["bytes"]
        and receipt["sha256"] == receipt["remote_sha256"]
        and (not full or receipt["sha256"] == file_sha256(path)),
        f"packet {k} failed local verification",
    )
    return path, receipt


def sealed_read(archive, receipt, name):
    b = archive.read(name)
    require(hashlib.sha256(b).hexdigest() == receipt["inner"][name], "unverified evaluation member")
    return b


def model_for(root):
    packet = root / "inputs/models.zip"
    require(
        file_sha256(packet) == "9380e60abff05afbaa1689b84d5d961f6ca7e9f5ca5e6ea6cc53dde781ad8b97",
        "wrong VO2 model",
    )
    with TemporaryDirectory() as d, zipfile.ZipFile(packet) as z:
        z.extractall(d)
        c = load_circuit(Path(d), REGISTRY, "VO2", 1, "cpu")
        c.policy.eval().requires_grad_(False)
    return c


def identity(root, arm, rev, c):
    if arm == "vo2":
        return c.initial_dynamics, None, None
    if arm == "original":
        packet = root / "inputs/external.zip"
        require(
            file_sha256(packet)
            == "aa7d8354f5f049d099c0e51e3d501b7e8dfeb8cc81409a798555770a86325690",
            "unverified original PPO endpoint",
        )
        with zipfile.ZipFile(packet) as z:
            card = json.loads(z.read("original/306/model_card.json"))
        require(card["checkpoint"] == ORIGINAL, "old endpoint mismatch")
    else:
        packet, receipt = verify_receipt(root, arm + "-306", full=False)
        with zipfile.ZipFile(packet) as z:
            card = json.loads(sealed_read(z, receipt, "model_card.json"))
        require(card["checkpoint"] == receipt["inner"]["checkpoint.pt"], "wrong binding")
    check_arm(card, arm, rev)
    require(
        card["audit"]["neutral"]["eligible"]
        and card["audit"]["neutral"]["finite_64s"]
        and card["identity"]["frozen"] == c.initial_frozen
        and card["identity"]["kl_reference"]["dynamics"] == c.initial_dynamics
        and card["identity"]["parent"] == c.parent_digest
        and card["privilege_check"]["privileged_removed"]
        and card["privilege_check"]["action_error"]
        == card["stage1_replay"]["restoration_error"]
        == card["replay"]["restoration_error"]
        == 0,
        "failed audit",
    )
    return card["dynamics"], card["checkpoint"], card["vectors"]


@torch.no_grad()
def report(root, arm, out):
    torch.set_num_threads(1)
    rev = (root / "revision").read_text().strip()
    c = model_for(root)
    return measure_packet(root, out, arm, rev, c, identity(root, arm, rev, c), PANELS)


@torch.no_grad()
def measure_packet(
    root,
    out,
    arm,
    rev,
    c,
    verified,
    panels,
    *,
    bias_audit=None,
    details=None,
    performance_only=False,
):
    """Use the same trace, actuator and scenario checks after endpoint verification."""
    dynamics, endpoint, vectors = verified
    n_cells = sum(map(len, panels.values()))
    filename, receipt = verify_receipt(root, arm + "-eval")
    records = {}
    results = {}
    out = out / arm
    out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(filename) as z:

        def payload(name):
            return sealed_read(z, receipt, name)

        summary = json.loads(payload("summary.json"))
        require(
            summary["arm"] == arm
            and summary["revision"] == rev
            and summary["checkpoint"] == endpoint
            and summary["inputs"] == dict(frozen=c.initial_frozen, dynamics=dynamics)
            and summary["tf32"] is False
            and len(summary["stimuli"]) == (0 if performance_only else 4)
            and len(summary["cells"]) == n_cells,
            "mismatched evaluation",
        )
        for offset, panel in panels.items():
            samples = {}
            order = []
            with zipfile.ZipFile(
                out / f"{offset}.zip", "x", compression=zipfile.ZIP_DEFLATED
            ) as grid:
                for world, motion in panel:
                    key = f"{offset}-{world}-{motion}"
                    item = summary["cells"][key]
                    require(
                        item["manifest"] == receipt["inner"][key + "/manifest.json"]
                        and item["odor"] == receipt["inner"][key + "/odor.npy"]
                        and item["rows"] == 4 * N,
                        "unbound panel",
                    )
                    manifest = payload(key + "/manifest.json")
                    meta = json.loads(manifest)
                    episodes = payload(key + "/episodes.jsonl")
                    rows = list(map(json.loads, episodes.splitlines()))
                    require(
                        meta["revision"] == rev
                        and meta["torch"] == summary["torch"]
                        and meta["device"].startswith("cuda")
                        and meta["seed"] == 1
                        and meta["offset"] == offset
                        and meta["n"] == N
                        and meta["split"] == "development"
                        and meta["parent"] == c.parent_digest
                        and meta["frozen"] == c.initial_frozen
                        and meta.get("bias_audit") == bias_audit
                        and meta["dynamics"] == dynamics
                        and meta["vectors"] == vectors
                        and meta["episodes"] == receipt["inner"][key + "/episodes.jsonl"]
                        and meta["trace"] == receipt["inner"][key + "/trace.pt"]
                        and validate(meta, rows) == (world, motion),
                        "changed scene or actor",
                    )
                    for f, body in [("manifest.json", manifest), ("episodes.jsonl", episodes)]:
                        info = zipfile.ZipInfo(key + "/" + f)
                        grid.writestr(info, body, compress_type=zipfile.ZIP_DEFLATED)
                    t = {
                        k: v.numpy()
                        for k, v in torch.load(
                            io.BytesIO(payload(key + "/trace.pt")),
                            weights_only=True,
                            map_location="cpu",
                        ).items()
                    }
                    t["odor"] = np.load(io.BytesIO(payload(key + "/odor.npy")), allow_pickle=False)
                    per, behavior = summarize_traces(c.policy, rows, t)
                    if details is not None:
                        details(per, t)
                    matched = matched_events(rows, t)
                    if world not in samples:
                        samples[world] = ([], [], [])
                    for dest, arr in zip(samples[world], (per, behavior, matched), strict=True):
                        dest.extend(arr)
                    order.extend(per)
                    del t
            records[str(offset)] = order
            results[str(offset)] = {world: metrics(*data) for world, data in samples.items()}
        stimuli = [] if performance_only else [stimulus(c.policy, z, i) for i in range(4)]
    require(sum(map(len, records.values())) == n_cells * 4 * N, "incomplete model")
    return write_new(
        out / "model.json",
        dict(
            arm=arm,
            revision=rev,
            device=summary["device"],
            torch=summary["torch"],
            dynamics=dynamics,
            checkpoint=endpoint,
            archive=receipt["sha256"],
            stimuli=stimuli,
            scores=results,
            episodes=records,
            grids={str(v): file_sha256(out / f"{v}.zip") for v in panels},
        ),
    )


def compare_pair(out, left, right, raw, plan, *, panels=PANELS):
    a, b = raw[left], raw[right]
    reports = {}
    phys = {}
    for offset in panels:
        paths = [[out / m / f"{offset}.zip"] for m in (left, right)]
        v = compare(*paths, range_audit=offset == 1000, wind_replication=offset == 25000)
        if offset not in (1000, 25000):
            one, two = [load_grid(paths[i])[0] for i in (0, 1)]
            for world, d in v["worlds"].items():
                for case in CONDITIONS:

                    def subset(grid, motion=None, *, name=case, key=world):
                        return [
                            r
                            for (w, m), entries in grid.items()
                            if w == key and (motion is None or motion == m)
                            for r in entries
                            if r["scenario"] == name
                        ]

                    d["paired"][case] = paired(subset(one), subset(two), range_audit=True)
                    for motion, pairs in d["motions"].items():
                        pairs[case] = paired(
                            subset(one, motion), subset(two, motion), range_audit=True
                        )
        reports[offset] = v
        for actor, side in ((a, "before"), (b, "after")):
            require(
                v[side]["dynamics"] == actor["dynamics"]
                and v[side]["revision"] == actor["revision"],
                "actor metadata mismatch",
            )
        block = str(offset)
        phys[block] = intervals(a["episodes"][block], b["episodes"][block], plan)
        for world, x in phys[block].items():
            ref = v["worlds"][world]["paired"]["occlusion"]
            for k in ("success", "collision"):
                require(
                    abs(x["occlusion"][k]["delta_pp"] - ref[k + "_pp"]) < 1e-9, "pairing changed"
                )
    return dict(
        before=left,
        after=right,
        six=development_targets(reports[1000]) if left == "vo2" else None,
        sensitivity=offset_sensitivity(reports[1000], reports[25000]),
        effects=phys,
        comparisons=reports,
    )


def compare_all(root, out):
    pairs = (("vo2", MODELS[1:]), ("original", MODELS[2:]), ("a3", MODELS[3:]))
    return compare_models(root, out, MODELS, PANELS, pairs)


def compare_models(root, out, arms, panels, pairs, *, seed=SEED):
    """Use the original six gates only on the primary VO2 block."""
    plan = plan_resampling(seed)
    models = {}
    stimuli = None
    for m in arms:
        r = read(out / m / "model.json")
        _, receipt = verify_receipt(root, m + "-eval", full=False)
        require(
            r["arm"] == m
            and r["archive"] == receipt["sha256"]
            and r["revision"] == (root / "revision").read_text().strip()
            and all(file_sha256(out / m / f"{off}.zip") == r["grids"][str(off)] for off in panels),
            "wrong report inputs",
        )
        models[m] = r
        same = [(x["seeds"], x["stimulus"]) for x in r["stimuli"]]
        if stimuli is None:
            stimuli = same
        require(same == stimuli, "unmatched sensory stimuli")
    require(len({(r["device"], r["torch"]) for r in models.values()}) == 1, "different hardware")
    results = {}
    for left, candidates in pairs:
        for right in candidates:
            pair = compare_pair(out, left, right, models, plan, panels=panels)
            name = left + "-to-" + right
            digest = write_new(out / "pairs" / (name + ".json"), pair)
            results[name] = dict(sha256=digest, six=pair["six"], effects=pair["effects"])
    return write_new(
        out / "comparisons.json",
        dict(
            intervals=dict(
                reps=REPS,
                seed=seed,
                unit="paired episode seed within motion; aligned across worlds",
                confidence=0.95,
            ),
            models={m: file_sha256(out / m / "model.json") for m in arms},
            comparisons=results,
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arm", required=True, choices=(*MODELS, "compare"))
    args = ap.parse_args()
    if args.arm == "compare":
        digest = compare_all(args.root, args.out)
    else:
        digest = report(args.root, args.arm, args.out)
    print("STEP2", args.arm, digest)


if __name__ == "__main__":
    main()
