"""Partition the measured, common-input turn contrast by the first direct return.

An i->j projection need not transmit information back to i, even if j->i exists.
This calculation is conditional on the actual secant slopes. It does not delete
connections or establish their necessity in a freely changing neural state.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.lesions import Perturbation
from scipy.sparse import csr_matrix

from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.step2_report import require
from scripts.v3.temporal_credit import forward_differences, reciprocal
from scripts.v3.temporal_data import load_a3
from scripts.v3.temporal_memory import cue, fixtures, verify
from scripts.v3.temporal_probe import REPS, SEED, interval


def partners(src, dst, n):
    key = src.astype(np.int64) * n + dst
    require(len(np.unique(key)) == len(key) and (src != dst).all(), "not a simple set of pairs")
    order = key.argsort()
    reverse = np.searchsorted(key[order], dst.astype(np.int64) * n + src)
    require((reverse < len(src)).all(), "missing return")
    ids = order[reverse]
    require(np.array_equal(src[ids], dst) and np.array_equal(dst[ids], src), "incomplete pairing")
    return ids


def partition(matrix, src, dst, weight, readout, initial, slopes, costs, decay, step):
    """Credit each path to its first completed A->B->A, retaining intervening leak.

    pending[k] is the no-return component at dst[k] whose last synaptic
    transmission used directed edge k. A new hop in the inverse direction must
    remove exactly that component from the no-return stream. The unconstrained
    adjoint accounts for *all* subsequent hops, including repeated returns.
    """
    n, b = initial.shape
    rev = partners(src, dst, n)
    q = np.zeros_like(initial, dtype=float)
    downstream = np.empty((len(slopes), n, b), dtype=float)
    reverse = matrix.T.tocsr()
    for i in range(len(slopes) - 1, -1, -1):
        if i + 1 in costs:
            q[readout] += costs[i + 1]
        downstream[i] = step * q
        q = decay * q + slopes[i] * (reverse @ downstream[i])
    total = (q * initial).sum(0)
    aggregate = csr_matrix((np.ones(len(dst)), (dst, np.arange(len(dst)))), shape=(n, len(dst)))
    pending = np.zeros((len(src), b))
    contributions = np.zeros_like(pending)
    no_return = initial.copy()
    leak = initial.copy()
    pure = np.zeros(b)
    intact_without_return = np.zeros(b)
    for i, slope in enumerate(slopes):
        factor = weight[:, None] * slope[src]
        first_current = factor * pending[rev]
        contributions += first_current * downstream[i, dst]
        pending = decay[dst] * pending + step[dst] * (factor * no_return[src] - first_current)
        projected = matrix @ (slope * no_return) - aggregate @ first_current
        no_return = decay * no_return + step * projected
        leak = decay * leak
        if i + 1 in costs:
            pure += (costs[i + 1] * leak[readout]).sum(0)
            intact_without_return += (costs[i + 1] * no_return[readout]).sum(0)
    part = contributions.sum(0)
    error = float(np.max(abs(total - intact_without_return - part)))
    require(error < 1e-7 and np.isfinite(contributions).all(), "path contributions do not close")
    return total, pure, intact_without_return - pure, contributions, error


def stats(x, plan):
    return dict(mean=float(x.mean()), ci=interval(x[plan].mean(1)))


def describe(g, slots, total, pure, other, part, indices):
    rng = np.random.default_rng(SEED)
    plan = rng.integers(len(indices), size=(REPS, len(indices)))

    def score(a):
        return stats(a[indices], plan)

    diff = part[:, indices].mean(1)
    a, b = g.type_index[g.pre[slots]], g.type_index[g.post[slots]]
    classes = len(g.type_names)
    pairs = np.minimum(a, b).astype(np.int64) * classes + np.maximum(a, b)
    unique, pos = np.unique(pairs, return_inverse=True)
    key = np.bincount(pos, weights=diff)
    order = np.argsort(-abs(key), kind="stable")
    top = []
    for i in order[:8]:
        first, second = divmod(int(unique[i]), classes)
        ids = np.flatnonzero(pos == i)
        top.append(
            dict(
                pair=[str(g.type_names[t]) for t in (first, second)],
                cycles=len(ids) // 2,
                score=score(part[ids].sum(0)),
            )
        )
    return dict(
        full=score(total),
        no_edge=score(pure),
        other=score(other),
        immediate_return=score(part.sum(0)),
        strongest=top,
    )


@torch.no_grad()
def run(wave, clean, replay, memory, out):
    torch.set_num_threads(1)
    p = load_a3(wave)
    g = p.graph
    record = read(memory / "summary.json")
    stream, _, ids = fixtures(p, clean, replay)
    require(
        ids == record["seed"] and file_sha256(memory / "responses.npz") == record["responses"],
        "source changed",
    )
    op = Perturbation.create(p)
    with np.load(memory / "responses.npz", allow_pickle=False) as z:
        ref = z[record["mapping"]["sham"]]
    starts, x = cue(p, stream)
    v = starts["both"]
    slopes, _, costs, turns, decay, step = forward_differences(
        p, v, x[:20], op, torch.empty(0, dtype=torch.long)
    )
    error_replay = verify(turns, ref[5:21, :, 1])
    initial = (v[:40].double() - v[40:].double()).T.numpy()
    weights = np.empty(g.n_edges)
    weights[op.layout.order] = op.matrix.values().numpy()
    mat = csr_matrix((weights, (g.post, g.pre)), shape=(g.n_nodes, g.n_nodes))
    slots = np.flatnonzero(reciprocal(g))
    total, pure, other, part, closure = partition(
        mat,
        g.pre[slots],
        g.post[slots],
        weights[slots],
        p.readout.node_indices.numpy(),
        initial,
        slopes,
        costs,
        decay,
        step,
    )
    measured = np.abs(turns[:, :40].astype(float) - turns[:, 40:]).mean(0)
    residual = verify(total, measured)
    result = {}
    for w, indices in (("wind", np.arange(20)), ("puff", np.arange(20, 40))):
        result[w] = describe(g, slots, total, pure, other, part, indices)
    out.mkdir(exist_ok=False, parents=True)
    digest = write_file(
        out / "parts.npz",
        lambda f: np.savez_compressed(
            f, slots=slots, per_slot=part, total=total, measured=measured, pure=pure, other=other
        ),
    )
    write_new(
        out / "summary.json",
        dict(
            worlds=result,
            source=record["responses"],
            data=digest,
            error=closure,
            replay=error_replay,
            residual=residual,
            cycles=len(slots) // 2,
            autapses=int((g.pre == g.post).sum()),
        ),
    )
    print("verified", residual, closure, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wave", "clean", "replay", "memory", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.wave, args.clean, args.replay, args.memory, args.out)
