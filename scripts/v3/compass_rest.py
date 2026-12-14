"""Isolated B0-B2 anatomical tables and untrained core rest only. No policy or export."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
import yaml
from connectome_extract.download import FILES
from connectome_extract.graph import assign_signs
from connectome_extract.rules import EdgeRule, brain_inputs, collect_edges
from connectome_extract.tables import load_annotations, load_neurotransmitters
from flytrack_core.contracts import file_sha256
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.model.config import ModelConfigV2
from flytrack_v2.model.core import ConnectomeCoreV2
from flytrack_v2.model.graph import GraphV2
from flytrack_v3.circuit import GRAPH, STEER
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.stability import NEUTRAL_DRIFT, NEUTRAL_PEAK, neutral_passes

from scripts.v3.circuit_io import ROOT, read, write_file, write_new
from scripts.v3.structure_audit import (
    BASE,
    BRANCH,
    COMPASS,
    CONFIG,
    LAT,
    anatomy,
    bounded,
    distances,
)


def inspect_graph(raw):
    hashes = {k: file_sha256(raw / n) for k, n in FILES.items()}
    if (
        hashes != read(BASE / "manifest.json")["source_sha256"]
        or file_sha256(LAT) != GRAPH
        or file_sha256(CONFIG) != "dff093ac5a25cb7b70dcd929c598569f7610b6768955c1c7d9787b45ba41d9dc"
    ):
        raise ValueError("wrong MaleCNS, extraction rule or A")
    a = GraphV2.load(LAT)
    cfg = yaml.safe_load(CONFIG.read_text())
    cols, path = cfg["columns"], raw / FILES["weights"]
    nodes = load_annotations(raw, cols).merge(
        load_neurotransmitters(raw, cols), on="id", how="left", validate="one_to_one"
    )
    nodes = assign_signs(nodes, cfg["nt_confidence_min"]).sort_values("id").reset_index(drop=True)
    allowed, seeds, dns = anatomy(nodes, cfg)
    ids = nodes.id.to_numpy()
    np.testing.assert_array_equal(ids[dns], np.sort(np.ravel(list(STEER.values()))))
    old = np.isin(ids, a.node_ids)
    add = nodes.type.isin(COMPASS).to_numpy() & allowed & nodes.sign.notna().to_numpy()
    mask = old | add
    if np.any(old & add) or np.any(mask & ~allowed) or np.any(add & dns):
        raise ValueError("overlap, forbidden anatomy or motor duplication")
    group = {}
    for k, n, sign in zip(COMPASS, [20, 22, 18, 42], [1, 1, 1, -1], strict=True):
        selected = add & nodes.type.eq(k).to_numpy()
        if int(selected.sum()) != n or not nodes.sign[selected].eq(sign).all():
            raise ValueError("unregistered compass cell or sign")
        group[k] = dict(count=n, sign=sign, imputed=int(nodes.nt_imputed[selected].sum()))
    selected = nodes[mask]
    idx = ids[mask]
    kept = old[mask]
    motors = dns[mask]
    sign = selected.sign.to_numpy(dtype=np.int8)
    side = selected.side.to_numpy(dtype=np.int8)
    seed = {k: x[mask] for k, x in seeds.items()}
    inputs = sum(BRANCH[k] * v for k, v in seed.items()).astype(np.uint8)
    if inputs[~kept].any():
        raise ValueError("additional sensor")
    types = np.concatenate([a.type_names, np.array(COMPASS)])
    lookup = {x: i for i, x in enumerate(types)}
    ti = np.array([lookup[k] for k in selected.type])
    for actual, ref in [
        (idx, a.node_ids),
        (ti, a.type_index),
        (sign, a.sign),
        (side, a.side),
        (inputs, a.input_mask),
    ]:
        np.testing.assert_array_equal(actual[kept], ref)
    rule = EdgeRule(cfg, nodes, path, cols)
    edges = collect_edges(path, cols, set(idx), rule)
    src, tgt = np.searchsorted(idx, edges.pre), np.searchsorted(idx, edges.post)
    order = np.lexsort((src, tgt))
    u, v, count = src[order], tgt[order], edges.synapse_count.to_numpy()[order]
    same = kept[u] & kept[v]
    for actual, ref in [
        (idx[u], a.node_ids[a.pre]),
        (idx[v], a.node_ids[a.post]),
        (count, a.synapse_count),
    ]:
        np.testing.assert_array_equal(actual[same], ref)
    if (len(u), int(count[~same].sum())) != (190347, 131188) or count.min() < 10:
        raise ValueError("unexpected induced edges")
    total = brain_inputs(path, cols, idx)
    raw_fan = np.array([total[x] for x in idx])
    np.testing.assert_array_equal(raw_fan[kept], a.brain_input_synapses)
    fan = np.bincount(v, weights=count, minlength=len(idx))
    changed = (fan[kept] > a.fan_in) & (a.fan_in > 0)
    if changed.sum() != 132 or not (fan[~kept] > 0).all():
        raise ValueError("unexpected normalization")
    coverage = fan[motors] / raw_fan[motors]
    if len(coverage) != 10 or coverage.min() < 0.4:
        raise ValueError("insufficient DN coverage")
    depth = distances(seed, motors, u, v, np.ones(len(idx), bool))
    onpath = (depth["motor"] >= 0) & np.logical_or.reduce([depth[k] >= 0 for k in seed])
    limits = dict(
        visual=cfg["downstream_hops"],
        odor=cfg["odor_downstream_hops"],
        wind=cfg["wind_downstream_hops"],
        motor=cfg["upstream_hops"],
    )
    within = int(bounded(depth, limits)[~kept].sum())
    if not onpath[~kept].all() or within != 0:
        raise ValueError("unexpected reachability")

    def extend(old_array):
        x = np.zeros(len(idx), dtype=old_array.dtype)
        x[kept] = old_array
        return x

    # Preserve all 19 lateral ORN splits. Only new edges get the default type-pair label.
    code = np.zeros(len(u), dtype=np.int64)
    code[same] = a.label_pairs[a.edge_label, 2]
    b = GraphV2(
        node_ids=idx,
        type_index=ti,
        type_names=types,
        side=side,
        sign=sign,
        pre=u,
        post=v,
        synapse_count=count.astype(np.float32),
        input_mask=inputs,
        group_mask=extend(a.group_mask),
        brain_input_synapses=raw_fan,
        subgraph_input_synapses=fan,
        protected=extend(a.protected),
        edge_type_pairs=np.column_stack([ti[u], ti[v], code]),
    )
    np.testing.assert_array_equal(b.label_pairs[b.edge_label[same]], a.label_pairs[a.edge_label])
    # Audit-only arrays in body ID coordinates. No V2 loader schema or learned tensors.
    arrays = dict(
        body=idx,
        kind=types[ti],
        nt_sign=sign,
        side=side,
        added=~kept,
        sensor=inputs,
        dn=motors,
        total_synapses=fan,
        from_body=idx[u],
        to_body=idx[v],
        count=count,
        source_sign=sign[u],
        lateral=code,
    )
    meta = dict(
        raw=hashes,
        source=GRAPH,
        counts=group,
        nodes=len(idx),
        edges=len(u),
        added_edges=int((~same).sum()),
        added_synapses=int(count[~same].sum()),
        negative_added_edges=int((sign[u[~same]] < 0).sum()),
        changed_normalizers=int(changed.sum()),
        added_on_path=int(onpath[~kept].sum()),
        added_within_original_hops=within,
        labels=len(b.label_pairs),
        dn_coverage={str(i): float(r) for i, r in zip(idx[motors], coverage, strict=True)},
    )
    return a, b, arrays, meta


def init_core(graph, seed):
    cfg = ModelConfigV2(init_seed=seed)
    c = ConnectomeCoreV2(graph, cfg, SensorContractV2()).eval().requires_grad_(False)
    if (cfg.tau_init_range_s, cfg.gain_init, cfg.activation_beta, c.substeps, c.neural_dt) != (
        (0.02, 2.0),
        0.9,
        10.0,
        5,
        0.01,
    ):
        raise ValueError("incorrect initial dynamics")
    return c


@torch.no_grad()
def resting(core):
    state = core.initial_state(1, "cpu")
    drive = torch.zeros_like(state)
    blocks = []
    with ScipyInference():
        for end in range(8, 65, 8):
            prior = state
            peaks = []
            for _ in range(160):
                state = core(state, drive)
                peaks.append(state.abs().max())
            maximum = torch.stack(peaks).max()
            finite = bool(maximum.isfinite())
            blocks.append(
                dict(
                    end_s=end,
                    finite=finite,
                    max_abs=float(maximum) if finite else None,
                    drift=float((state - prior).abs().max()) if finite else None,
                )
            )
            if not finite:
                break
    return dict(
        blocks=blocks,
        passed=neutral_passes(blocks),
        tau_sha256=hashlib.sha256(core.time_constants().numpy().tobytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to(ROOT / "runs/v3"):
        raise ValueError("new isolated V3 directory required")
    torch.set_num_threads(1)
    a, b, arrays, meta = inspect_graph(args.raw)
    meta["inventory"] = write_file(
        out / "anatomy-only.npz", lambda f: np.savez_compressed(f, **arrays)
    )
    print("B0-B1", write_new(out / "anatomy.json", meta), flush=True)
    results = []
    for seed in range(1, 6):
        first, second = init_core(a, seed), init_core(b, seed)
        n = len(a.type_names)
        np.testing.assert_array_equal(a.type_names, b.type_names[:n])
        # Same draws and parameters. Different vector lengths can round softplus
        # differently on ARM, so record the effective difference as well.
        if not torch.equal(first.tau_theta, second.tau_theta[:n]):
            raise ValueError("initialization mismatch")
        x, y = first.time_constants(), second.time_constants()[:n]
        torch.testing.assert_close(x, y, atol=1e-7, rtol=0)
        row = dict(
            seed=seed,
            same_tau_theta=True,
            max_tau_roundoff_s=float((x - y).abs().max()),
            A=resting(first),
            B=resting(second),
        )
        print("REST", seed, row["A"]["passed"], row["B"]["passed"], flush=True)
        results.append(row)
    print(
        "B2",
        write_new(
            out / "rest.json",
            dict(
                results=results,
                peak_limit=NEUTRAL_PEAK,
                drift_limit=NEUTRAL_DRIFT,
                drive=0,
                scope="untrained CPU neutral only",
            ),
        ),
    )


if __name__ == "__main__":
    main()
