"""Audit actual edge permutations saved on the machine used for a paired trial."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, load_circuit
from flytrack_v3.lesions import digest
from flytrack_v3.narrow import NarrowInference

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new


def retention(g, source, magnitude):
    """Count fixed slots separately from original pairs retained in other slots."""
    n = g.n_nodes
    p, q = g.pre.astype(np.int64), g.post.astype(np.int64)
    cnt = g.synapse_count.astype(np.int64)
    if (
        source.dtype.kind not in "iu"
        or source.shape != p.shape
        or source.min() < 0
        or source.max() >= n
    ):
        raise ValueError("invalid source indices")
    t = source.astype(np.int64)
    if (
        magnitude.shape != p.shape
        or not np.isfinite(magnitude).all()
        or (magnitude < 0).any()
        or magnitude.sum() <= 0
    ):
        raise ValueError("invalid edge magnitudes")
    new = t * n + q
    if (
        (t == q).any()
        or len(np.unique(new)) != g.n_edges
        or not np.array_equal(g.sign[t], g.sign[p])
        or not np.array_equal(g.side[t], g.side[p])
        or any(
            not np.array_equal(
                np.bincount(p, weights=w, minlength=n), np.bincount(t, weights=w, minlength=n)
            )
            for w in (None, cnt)
        )
    ):
        raise ValueError("non-conserving rewire")
    keys = np.stack([g.sign[p], g.side[p], g.side[q], cnt], axis=1)
    _, index, size = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    alone = size[index] == 1
    if (t[alone] != p[alone]).any():
        raise ValueError("singleton changed")

    def probe(mask):
        return dict(
            edges=int(mask.sum()),
            synapses=int(cnt[mask].sum()),
            edge_fraction=float(mask.mean()),
            synapse_fraction=float(cnt[mask].sum() / cnt.sum()),
            absolute_weight_fraction=float(magnitude[mask].sum() / magnitude.sum()),
        )

    return dict(
        singleton=probe(alone),
        unchanged_slots=probe(t == p),
        retained_connections=probe(np.isin(p * n + q, new)),
        all_slots=probe(np.ones_like(p, dtype=bool)),
    )


def manifest(z):
    (member,) = [x for x in z.namelist() if x.endswith("/manifest.json")]
    return json.loads(z.read(member)), member.removesuffix("manifest.json")


@torch.no_grad()
def audit(args):
    c = load_circuit(args.models, REGISTRY, "VO2", args.seed)
    restore_vectors(c, args.vectors)
    g, core = c.policy.graph, c.policy.core
    dyn = fingerprint(changes(c.policy))
    weights = core.weight_values().abs().double().numpy()[np.argsort(core.csr.order)]
    prior = []
    for path in args.trials:
        with zipfile.ZipFile(path) as z:
            base, _ = manifest(z)
            if base["dynamics"] != dyn or not base["sham_identical"]:
                raise ValueError("wrong checkpoint or invalid sham")
            prior.append(base["interventions"])
    report = {}
    with zipfile.ZipFile(args.arrays) as z:
        meta, prefix = manifest(z)
        if meta["dynamics"] != dyn:
            raise ValueError("wrong arm weights")
        for seed in (3901, 3902, 3903):
            key = f"rewire/{seed}"
            if "groups" in meta:
                stats = meta["groups"][key]
                name = f"{seed}.npy"
            else:
                stats = meta["interventions"][key]
                name = stats["array"]["path"]
            raw = z.read(prefix + name)
            src = np.load(io.BytesIO(raw), allow_pickle=False)
            h = digest(src)
            if h != stats["source_sha256"] or any(p[key]["source_sha256"] != h for p in prior):
                raise ValueError("source mismatch with actual interventions")
            shares = retention(g, src, weights)
            for row, values in shares.items():
                for metric, value in values.items():
                    if not np.isclose(stats[row][metric], value, rtol=0, atol=1e-9):
                        raise ValueError(f"incorrect {row} {metric}")
            report[key] = dict(source_sha256=h, **shares)
    return dict(
        dynamics=dyn,
        arrays=file_sha256(args.arrays),
        trials=[file_sha256(p) for p in args.trials],
        groups=report,
    )


if __name__ == "__main__":
    from contextlib import nullcontext

    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "vectors", "arrays", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--narrow", type=Path)
    cli.add_argument("--seed", type=int, default=1)
    cli.add_argument("--trials", type=Path, nargs="*", default=[])
    args = cli.parse_args()
    torch.set_num_threads(1)
    with NarrowInference(args.narrow) if args.narrow else nullcontext():
        result = audit(args)
    print("VERIFIED", write_new(args.out, result))
    for k, s in result["groups"].items():
        print(k, s["unchanged_slots"], s["retained_connections"])
