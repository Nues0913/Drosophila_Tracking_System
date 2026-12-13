"""Read-only MaleCNS anatomy study. No policy, graph export or inferred PFGs signs."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from connectome_extract.download import FILES
from connectome_extract.graph import assign_signs, select_types
from connectome_extract.rules import EdgeRule, brain_inputs, collect_edges, in_sorted
from connectome_extract.tables import edge_batches, load_annotations, load_neurotransmitters
from flytrack_core.contracts import GROUP_OLFACTORY, GROUP_VISUAL, GROUP_WIND, file_sha256
from flytrack_v3.circuit import GRAPH, SPEED, STEER

from scripts.v3.circuit_io import ROOT, read, write_new

COMPASS = ("PEN_a(PEN1)", "PEN_b(PEN2)", "PEG", "Delta7")
CELLS = COMPASS + (
    "EPG",
    "ExR6",
    "PFL3",
    "PFNa",
    "hDeltaC",
    "FB5AB",
    "FC2A",
    "FC2B",
    "FC2C",
    "hDeltaK",
    "PFGs",
    "FB6M",
    "FB5V_a",
    "FB5V_b",
    "FB5V_c",
    *STEER,
)
BRANCH = {"visual": GROUP_VISUAL, "odor": GROUP_OLFACTORY, "wind": GROUP_WIND}
BASE = ROOT / "data/subgraphs/v2_main"
LAT = ROOT / "data/subgraphs/v2_cx_lat/graph.npz"
CONFIG = ROOT / "configs/v2/extraction/v2_main.yaml"


def hops(start, pre, post, limit=None):
    """Directed multi-source distances, -1 for unreachable."""
    d = np.where(start, 0, -1)
    k = 0
    while limit is None or k < limit:
        hits = post[(d[pre] == k) & (d[post] < 0)]
        if not len(hits):
            break
        k += 1
        d[hits] = k
    return d


def distances(seeds, motor, pre, post, mask, limits=None):
    keep = mask[pre] & mask[post]
    u, v = pre[keep], post[keep]
    groups = {**seeds, "motor": motor}
    return {
        k: hops(
            start & mask,
            *((v, u) if k == "motor" else (u, v)),
            None if limits is None else limits[k],
        )
        for k, start in groups.items()
    }


def bounded(d, limits):
    passed = {k: (v >= 0) & (v <= limits[k]) for k, v in d.items()}
    return (passed["visual"] | passed["odor"] | passed["wind"]) & passed["motor"]


def fixed_point(seeds, motor, pre, post, mask, limits):
    # Each incident edge already carries >=10 synapses, above the degree floor of 5.
    while True:
        keep = bounded(distances(seeds, motor, pre, post, mask, limits), limits)
        if np.array_equal(keep, mask):
            return keep
        mask = keep


def anatomy(nodes, cfg):
    s = cfg["selection"]

    def select(k):
        return nodes.id.isin(select_types(nodes, s[k + "_patterns"], k)).to_numpy()

    seeds = {k: select(k + "_seed") for k in BRANCH}
    motor = select("turn_dn") | select("forward_dn")
    root = nodes[cfg["columns"]["root_side"]].fillna("").str.lower()
    side = np.select([root.isin(["l", "left"]), root.isin(["r", "right"])], [-1, 1], 0)
    nodes.loc[seeds["wind"], "side"] = side[seeds["wind"]].astype(np.int8)
    ok = (
        nodes.type.ne("")
        & nodes.superclass.isin(cfg["allowed_superclasses"])
        & ~nodes["class"].isin(cfg["excluded_classes"])
    ).to_numpy()
    for pattern in cfg["excluded_type_patterns"]:
        ok &= ~nodes.type.str.fullmatch(pattern, na=False).to_numpy()
    ok &= ~((seeds["odor"] | seeds["wind"]) & nodes.side.eq(0).to_numpy())
    return ok, {k: v & ok for k, v in seeds.items()}, motor


def raw_pairs(path, columns, nodes, rule):
    """Anatomical counts before sign assignment or reachability constraints."""
    focus = nodes[nodes.type.isin(CELLS)]
    ids, labels = focus.id.to_numpy(), focus.type.to_numpy()
    pieces = []
    for u, v, w in edge_batches(path, columns):
        keep = in_sorted(u, ids) & in_sorted(v, ids)
        if keep.any():
            pieces.append(np.stack((u[keep], v[keep], w[keep]), axis=1))
    u, v, w = np.concatenate(pieces).astype(np.int64).T
    eligible = rule.mask(u, v, w)
    names = np.array(CELLS)
    lookup = {t: i for i, t in enumerate(names)}
    codes = np.array([lookup[t] for t in labels])
    keys = codes[np.searchsorted(ids, u)] * len(names) + codes[np.searchsorted(ids, v)]
    result = {}
    for key in np.unique(keys):
        i, j = divmod(int(key), len(names))
        select = keys == key
        result[f"{names[i]}->{names[j]}"] = {
            label: [int(test.sum()), int(w[test].sum())]
            for label, test in (
                ("raw", select),
                ("edge10", select & (w >= rule.minimum)),
                ("eligible", select & eligible),
            )
        }
    return result


def propagation(pre, post, count, sign, x):
    """Linear contributions only. Verify CSR products against edgewise accumulation."""
    from scipy.sparse import csr_matrix

    if not np.isin(sign, [-1, 1]).all():
        raise ValueError("unsigned neuron in transmission test")
    n = len(sign)
    total = np.bincount(post, weights=count, minlength=n)
    w = 0.9 * sign[pre] * count / total[post]
    matrix = csr_matrix((w, (post, pre)), shape=(n, n))
    for _ in range(12):
        y = matrix @ x
        for col in range(x.shape[1]):
            check = np.bincount(post, weights=x[pre, col] * w, minlength=n)
            np.testing.assert_allclose(y[:, col], check, atol=1e-13, rtol=1e-12)
        x = y
        yield x


def trace(ids, types, side, sign, seed, pre, post, count):
    dn = np.searchsorted(ids, list(STEER.values()))
    np.testing.assert_array_equal(ids[dn], list(STEER.values()))
    speed = [list(STEER).index(k) for k in SPEED]
    cols = {
        f"{k}_{mode}": v * scale
        for k, v in seed.items()
        for mode, scale in [("diff", -side), ("sum", 1)]
    }
    x = np.stack(list(cols.values()), axis=1).astype(float)
    curves = {key: [] for key in cols}
    groups = {k: types == k for k in CELLS if (types == k).any()}
    for y in propagation(pre, post, count, sign, x):
        rate = y[dn]
        means = {k: np.abs(y[m]).mean(axis=0) for k, m in groups.items()}
        for i, key in enumerate(cols):
            curves[key].append(
                {
                    "diff": (rate[:, 0, i] - rate[:, 1, i]).tolist(),
                    "sum": rate[speed, :, i].sum(axis=1).tolist(),
                    "mean_abs": {k: float(v[i]) for k, v in means.items()},
                }
            )
    return curves


def dn_contrast(curves, sensor):
    """Sum |L-R| over the five pairs per unit L1 input, per hop (paper Fig. 2b)."""
    return {
        k: [float(np.abs(t["diff"]).sum() / mask.sum()) for t in curves[f"{k}_diff"]]
        for k, mask in sensor.items()
    }


def measure(nodes, seeds, motor, pre, post, weight, mask, lat, brain, limits):
    local = nodes[mask]
    ids, types = local.id.to_numpy(), local.type.to_numpy()
    sign, side = local.sign.to_numpy(), local.side.to_numpy()
    sensor = {k: x[mask] for k, x in seeds.items()}
    ix = np.cumsum(mask) - 1
    keep = mask[pre] & mask[post]
    u, v, w = ix[pre[keep]], ix[post[keep]], weight[keep]
    old = np.isin(ids, lat["node_ids"])
    old_edges = old[u] & old[v]
    np.testing.assert_array_equal(ids[old], lat["node_ids"])
    np.testing.assert_array_equal(types[old], lat["type_names"][lat["type_index"]])
    np.testing.assert_array_equal(sign[old], lat["sign"])
    np.testing.assert_array_equal(side[old], lat["side"])
    np.testing.assert_array_equal(
        sum(BRANCH[k] * x for k, x in sensor.items())[old], lat["input_mask"]
    )
    if any(x[~old].any() for x in [*sensor.values(), motor[mask]]):
        raise ValueError("changed sensory or motor seeds")
    order = np.lexsort((u[old_edges], v[old_edges]))
    for arr, name in ((ids[u], "pre"), (ids[v], "post")):
        np.testing.assert_array_equal(arr[old_edges][order], lat["node_ids"][lat[name]])
    np.testing.assert_array_equal(w[old_edges][order], lat["synapse_count"])
    fan = np.bincount(v, weights=w, minlength=len(ids))
    np.testing.assert_array_equal(
        np.bincount(v[old_edges], weights=w[old_edges], minlength=len(ids))[old],
        lat["subgraph_input_synapses"],
    )
    raw = np.array([brain[i] for i in ids])
    np.testing.assert_array_equal(raw[old], lat["brain_input_synapses"])
    coverage = {
        str(i): float(c)
        for i, c in zip(ids[motor[mask]], fan[motor[mask]] / raw[motor[mask]], strict=True)
    }
    diluted = 1 - lat["subgraph_input_synapses"] / np.maximum(1, fan[old])
    changed = (fan[old] > lat["subgraph_input_synapses"]) & (lat["subgraph_input_synapses"] > 0)
    dilution = {}
    for k in np.unique(types[old][changed]):
        m = (types[old] == k) & changed
        dilution[k] = [int(m.sum()), float(diluted[m].mean()), float(diluted[m].max())]
    d = distances(sensor, motor[mask], u, v, np.ones(len(ids), bool))
    reachable = (d["motor"] >= 0) & np.logical_or.reduce([d[k] >= 0 for k in sensor])
    curves = trace(ids, types, side, sign, sensor, u, v, w)
    return {
        "nodes": len(ids),
        "edges": len(w),
        "synapses": int(w.sum()),
        "dn_coverage": coverage,
        "within_size_and_coverage": bool(
            8000 <= len(ids) <= 15000 and len(w) <= 200000 and min(coverage.values()) >= 0.4
        ),
        "seed_count": {k: int(x.sum()) for k, x in sensor.items()},
        "retained_input_loss_count_mean_max": dilution,
        "on_path": int(reachable.sum()),
        "added_on_path": int((reachable & ~old).sum()),
        "added_bounded": int((bounded(d, limits) & ~old).sum()),
        "added_by_type": {k: int((~old & (types == k)).sum()) for k in COMPASS},
        "trace": curves,
        "dn_contrast": dn_contrast(curves, sensor),
    }


def audit(raw):
    hashes = {k: file_sha256(raw / name) for k, name in FILES.items()}
    if (
        hashes != read(BASE / "manifest.json")["source_sha256"]
        or file_sha256(LAT) != GRAPH
        or file_sha256(CONFIG) != "dff093ac5a25cb7b70dcd929c598569f7610b6768955c1c7d9787b45ba41d9dc"
        or file_sha256(BASE / "graph.npz")
        != "a4dca0d775d48025a95cf962cf88c899b91b8de4052dc8d886dba9c66b881dea"
    ):
        raise ValueError("unexpected extraction inputs")
    cfg = yaml.safe_load(CONFIG.read_text())
    cols, path = cfg["columns"], raw / FILES["weights"]
    nodes = load_annotations(raw, cols).merge(
        load_neurotransmitters(raw, cols), on="id", how="left", validate="one_to_one"
    )
    nodes = assign_signs(nodes, cfg["nt_confidence_min"]).sort_values("id").reset_index(drop=True)
    ids = nodes.id.to_numpy()
    ok, seeds, motor = anatomy(nodes, cfg)
    np.testing.assert_array_equal(ids[motor], np.sort(np.ravel(list(STEER.values()))))
    rule = EdgeRule(cfg, nodes, path, cols)
    edges = collect_edges(path, cols, set(ids[ok]), rule)
    u, v = np.searchsorted(ids, edges.pre), np.searchsorted(ids, edges.post)
    weight = edges.synapse_count.to_numpy()
    limits = {
        "visual": cfg["downstream_hops"],
        "odor": cfg["odor_downstream_hops"],
        "wind": cfg["wind_downstream_hops"],
        "motor": cfg["upstream_hops"],
    }
    d = distances(seeds, motor, u, v, ok)
    start = bounded(d, limits)
    signed = nodes.sign.notna().to_numpy()
    fixed = fixed_point(seeds, motor, u, v, start & signed, limits)
    with np.load(BASE / "graph.npz") as base:
        np.testing.assert_array_equal(ids[fixed], base["node_ids"][base["protected"] == 0])
        repaired = np.isin(ids, base["node_ids"])
    with np.load(LAT) as f:
        lat = dict(f)
    a = np.isin(ids, lat["node_ids"])
    b = a | (nodes.type.isin(COMPASS).to_numpy() & ok & signed)
    if np.any(repaired & ~a) or np.any(b & ~(ok & signed)):
        raise ValueError("outside anatomical scope")
    stages = dict(
        scoped=ok,
        signed=signed,
        imputed=nodes.nt_imputed.to_numpy(),
        bounded=start,
        after_nt=start & signed,
        fixed=fixed,
        base=repaired,
        A=a,
        B=b,
    )
    inventory = {}
    for name in CELLS:
        subset = nodes.type.eq(name).to_numpy()
        inventory[name] = {
            "count": int(subset.sum()),
            "nt": nodes.NT[subset].fillna("").value_counts().to_dict(),
            "stages": {k: int(x[subset].sum()) for k, x in stages.items()},
            "hops": {k: x[subset].tolist() for k, x in d.items()},
            "ids": ids[subset].tolist(),
            "ids_at_stage": {k: ids[subset & x].tolist() for k, x in stages.items()},
        }
    brain = brain_inputs(path, cols, ids[b])
    return {
        "raw_sha256": hashes,
        "graph_sha256": GRAPH,
        "limits": limits,
        "cells": inventory,
        "totals": {k: int(x.sum()) for k, x in stages.items()},
        "pairs": raw_pairs(path, cols, nodes, rule),
        "turn_order": list(STEER),
        "speed_order": list(SPEED),
        "cases": {
            k: measure(nodes, seeds, motor, u, v, weight, m, lat, brain, limits)
            for k, m in [("A", a), ("B", b)]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(write_new(args.out, audit(args.raw)))
