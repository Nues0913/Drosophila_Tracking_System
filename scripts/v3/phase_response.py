"""Read-only response analyses, separate from any simulation or policy update."""

import numpy as np

from scripts.v3.phase_common import MODELS, N
from scripts.v3.phase_decision import primary, sample
from scripts.v3.phase_gate import DT
from scripts.v3.phase_probe import PAIRS


def latency(trace, floor):
    """Bin end in seconds. Two consecutive bins at/above 10% peak and absolute floor."""
    trace = np.asarray(trace, dtype=float)
    if trace.ndim != 2 or trace.shape[1] < 2 or not np.isfinite(trace).all() or not floor > 0:
        raise ValueError("invalid latency panel")
    peak = np.abs(trace).max(1)
    above = np.abs(trace) >= np.maximum(peak * 0.10, floor)[:, None]
    holds = above[:, 1:] & above[:, :-1]
    when = (holds.argmax(1) + 1) * DT
    return np.where(holds.any(1), when, np.nan)


def response(x, floor, source=None):
    onset = latency(x, floor)
    ok = np.isfinite(onset)
    idx = np.abs(x).argmax(1)
    lags = onset - source if source is not None else np.full_like(onset, np.nan)
    shared = lags[np.isfinite(lags)]
    return dict(
        n=len(x),
        observed=int(ok.sum()),
        median_s=float(np.median(onset[ok])) if ok.any() else None,
        shared_onsets=len(shared),
        median_from_input_s=float(np.median(shared)) if len(shared) else None,
        positive_peak=int((x[np.arange(len(x)), idx] > 0).sum()),
        negative_peak=int((x[np.arange(len(x)), idx] < 0).sum()),
        mean_peak=float(np.abs(x).max(1).mean()),
        mean_signed_peak=float(x[np.arange(len(x)), idx].mean()),
        mean_last=float(x[:, -1].mean()),
        mean_abs_last=float(np.abs(x[:, -1]).mean()),
        mean_absolute=np.abs(x).mean(0).tolist(),
        mean_signed=x.mean(0).tolist(),
    )


def summarize_transmission(panel, data):
    report = {}
    for i, name in enumerate(PAIRS):
        z = {key: x[i] for key, x in data.items()}
        rates = z["layers"]
        commands = z["command"][:, :, 0] - z["command"][:, :, 1]
        if len(rates.shape) != 3 or rates.shape[1:] != (60, len(panel)):
            raise ValueError("invalid transmission panel")
        if name == "placebo" and (np.any(rates) or np.any(commands)):
            raise ValueError("null response")
        front = {"wind": "JO", "visual": "LC"}.get(name, "ORN")
        source = latency(rates[:, :, panel.index(front)], 1e-7)
        metrics = {k: response(rates[:, :, j], 1e-7, source) for j, k in enumerate(panel)}
        metrics.update(
            speed=response(commands[:, :, 0], 0.001, source),
            turn=response(commands[:, :, 1], 0.01, source),
        )
        for key in ("receptors", "sensors", "latent"):
            diff = z[key][:, :, 0] - z[key][:, :, 1]
            metrics[key] = response(np.sqrt(np.mean(diff**2, axis=2)), 1e-7)
        report[name] = metrics
    return report


def propagation(root):
    results = {}
    for model in MODELS:
        batches = []
        direction = []
        distractor = []
        summary = {}
        anatomy = None
        for i in range(4):
            meta, z = sample(root, model, "baseline", i)
            spec = meta["report"]
            if tuple(spec["pairs"]) != PAIRS or anatomy is not None and anatomy != spec["anatomy"]:
                raise ValueError("inconsistent assay")
            anatomy = spec["anatomy"]
            with z:
                if (
                    not (z["fixture_closing"][:N] > 0.03).all()
                    or not (z["fixture_closing"][N:] < -0.03).all()
                    or not np.allclose(z["fixture_gap"][:, -1], 0.64)
                    or not np.array_equal(
                        z["fixture_antennae"][:, :N], z["fixture_antennae"][:, N:]
                    )
                    or not np.array_equal(z["fixture_bearing"][:N], z["fixture_bearing"][N:])
                ):
                    raise ValueError("motion not paired")
                batch = {
                    k: z[k].astype(float)
                    for k in ("layers", "command", "latent", "receptors", "sensors")
                }
                if batch["command"].shape != (len(PAIRS), N, 60, 2, 2):
                    raise ValueError("incomplete directional contrast")
                if i >= 2 and (
                    np.any(batch["layers"][PAIRS.index("wind")]) or np.any(z["fixture_valid"][:, 3])
                ):
                    raise ValueError("absent wind responded")
                batches.append(batch)
                traces = {}
                for field in ("hold", "natural", "vision_only", "orn_only", "null"):
                    x = z["intact_" + field]
                    traces[field] = 0.5 * (x[:, 0] - x[:, 1])
                traces["dn_rms"] = (
                    np.mean(
                        (z["intact_hold_dn"][:, 0] - z["intact_hold_dn"][:, 1]) ** 2,
                        axis=2,
                        keepdims=True,
                    )
                    ** 0.5
                )
                traces["state_rms"] = z["intact_central_rms"][:, :, None]
                direction.append(traces)
                distractor.append(cue_diagnostic(z))
                memory = primary(z)
                summary[str(i)] = dict(
                    memory={k: float(v.mean()) for k, v in memory.items()},
                    directions=[
                        int((memory["seconds"] > 0).sum()),
                        int((memory["seconds"] >= 0.5).sum()),
                        int((memory["seconds"] >= 1.0).sum()),
                        int((memory["seconds"] >= 4.0).sum()),
                    ],
                )
        for name, cells in (("wind", [0, 1]), ("v1compat", [2, 3]), ("all", list(range(4)))):
            data = {k: np.concatenate([batches[i][k] for i in cells], axis=1) for k in batches[0]}
            keep = {}
            for field in direction[0]:
                y = np.concatenate([direction[i][field] for i in cells]).astype(float)
                keep[field] = dict(
                    mean_abs=np.abs(y).mean(0).tolist(),
                    mean=y.mean(0).tolist(),
                    selected={
                        str((j + 1) * DT): np.abs(y[:, j]).mean(0).tolist()
                        for j in [0, 4, 9, 19, 39, 79, 159, 599]
                        if j < y.shape[1]
                    },
                )
            cues = {
                key: np.concatenate([distractor[i][key] for i in cells], axis=0)
                .mean((0, 1))
                .tolist()
                for key in distractor[0]
            }
            summary[name] = dict(
                cue=cues, transmission=summarize_transmission(spec["layers"], data), history=keep
            )
        results[model] = dict(summary=summary, anatomy=anatomy)
    return results


def cue_diagnostic(z):
    """Ceiling check. These descriptive quantities never enter the preregistered decision."""
    arms = {
        k: z["intact_" + k][:, :, :, 1].astype(float) for k in ("brief", "reverse", "congruent")
    }
    if any(x.shape != (N, 2, 25) or not np.isfinite(x).all() for x in arms.values()):
        raise ValueError("incomplete distractor controls")
    if not np.array_equal(arms["brief"][:, :, :5], arms["reverse"][:, :, :5]):
        raise ValueError("false and real change did not start with the same signal")
    oriented = {k: v * np.array([1.0, -1.0])[None, :, None] for k, v in arms.items()}
    brief = oriented["brief"]
    effect = oriented["congruent"] - brief
    return dict(
        brief_wrong_during=(brief[:, :, :5] < 0).any(2),
        brief_wrong_after=(brief[:, :, 5:] < 0).any(2),
        brief_comparable_wrong=(oriented["congruent"][:, :, 5:] < 0).any(2),
        extra_turn_abs=np.abs(effect).mean(2),
        brief=brief,
        congruent=oriented["congruent"],
        reverse=oriented["reverse"],
    )


def distances(pre, post, n, start):
    """Minimum directed edge count from a set of inputs. Does not infer dynamic mediation."""
    hops = np.full(n, -1, dtype=int)
    hops[start] = 0
    front = np.asarray(start)
    i = 0
    while len(front):
        i += 1
        frontier = np.unique(post[np.isin(pre, front)])
        front = frontier[hops[frontier] < 0]
        hops[front] = i
    return hops


def pathways(sealed, response):
    out = {}
    for family, m, others in (("A", "ap", ("av", "a3")), ("B", "bp", ("bv",))):
        anatomy = response[m]["anatomy"]
        if any(response[x]["anatomy"] != anatomy for x in others):
            raise ValueError("anatomy changed between conditions")
        with np.load(
            sealed / family / "VO2/seed_1/stage2/final/graph.npz", allow_pickle=False
        ) as z:
            labels = z["node_ids"]
            idx = {b: i for i, b in enumerate(labels)}
            nodes = {k: np.array([idx[b] for b in v]) for k, v in anatomy["bodies"].items()}
            pre, post = z["pre"], z["post"]
            counts = z["synapse_count"]
            edges = {}
            layers = {}
            for key, source in nodes.items():
                select = np.isin(pre, source)
                hops = distances(pre, post, len(labels), source)
                for target, dest in nodes.items():
                    subset = select & np.isin(post, dest)
                    if subset.any():
                        edges[key + "->" + target] = [int(subset.sum()), int(counts[subset].sum())]
                    if key not in ("ORN", "PN", "LH", "LC", "JO", "EPG", "CX", "PFL3"):
                        continue
                    valid = hops[dest]
                    reached = valid[valid >= 0]
                    layers[key + "->" + target] = dict(
                        n=len(valid),
                        reached=len(reached),
                        min=int(reached.min()) if len(reached) else None,
                        max=int(reached.max()) if len(reached) else None,
                    )
            if edges != anatomy["direct_edges"]:
                raise ValueError("unverified projection")
            out[family] = dict(n=len(labels), edges=len(pre), direct=edges, hops=layers)
    return out


def identical_speed(root, weights, bodies):
    """Exploratory paired check before closed-loop state divergence. Has no role in the gate."""
    from scripts.v3.phase_pairs import speed_parts

    cells = []
    for i in range(4):
        same = {}
        token = None
        for model in ("ap", "a3"):
            meta, packet = sample(root, model, "baseline", i)
            with packet as z:
                report = meta["report"]
                if token is not None and report["stimulus"] != token:
                    raise ValueError("different stimuli")
                token = report["stimulus"]
                commands = z["command"]
                rates = z["dn"]
                latent = z["latent"]
                mask = np.ones((N, 60), dtype=bool)
                data = {}
                for key, stimulus, side, when in [
                    ("strong", "strength", 0, slice(None)),
                    ("weak", "strength", 1, slice(None)),
                    ("matched", "placebo", 0, slice(None)),
                    ("inward", "motion", 0, slice(None)),
                    ("outward", "motion", 1, slice(None)),
                    ("inward_end", "motion", 0, slice(-1, None)),
                    ("outward_end", "motion", 1, slice(-1, None)),
                ]:
                    j = PAIRS.index(stimulus)
                    parts = speed_parts(
                        dict(x=rates[j, :, :, side], latent=latent[j, :, :, side], live=mask),
                        weights,
                        bodies,
                    )
                    parts["speed"] = commands[j, :, :, side, 0]
                    parts["turn_abs"] = np.abs(commands[j, :, :, side, 1])
                    data[key] = {
                        k: val[:, when].mean(1, dtype=np.float64) for k, val in parts.items()
                    }
                hold = z["intact_hold"]
                for key, start, stop in (("no_odor_0_4", 0, 80), ("no_odor_8_30", 160, 600)):
                    data[key] = {
                        "speed": hold[:, :, start:stop, 0].mean((1, 2), dtype=np.float64),
                        "turn_abs": np.abs(hold[:, :, start:stop, 1]).mean(
                            (1, 2), dtype=np.float64
                        ),
                    }
                same[model] = data
        cells.append(same)
    res = {}
    for name, idx in (("all", range(4)), ("wind", (0, 1)), ("v1compat", (2, 3))):
        result = {}
        for key, values in cells[0]["ap"].items():
            result[key] = {}
            for metric in values:
                a, b = (
                    np.concatenate([cells[c][m][key][metric] for c in idx]) for m in ("ap", "a3")
                )
                result[key][metric] = dict(
                    n=len(a),
                    ap=float(a.mean()),
                    a3=float(b.mean()),
                    delta=float((b - a).mean()),
                    lower_count=int((b < a).sum()),
                )
        res[name] = result
    return res
