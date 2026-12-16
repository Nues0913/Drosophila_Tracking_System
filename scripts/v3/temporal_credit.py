"""Exploratory secant decomposition of the paired, common-input turn contrast.

This is an analysis of two finite trajectories, not an actor, optimiser or
estimate of the effect of surgically removing a cell. Edge scores can count
one path more than once. Verify any candidate with a separate intervention.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint
from flytrack_v3.lesions import Perturbation
from scipy.sparse import csr_matrix

from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import load_a3
from scripts.v3.temporal_memory import cue, fixtures, verify


def secant(x, y, slope):
    """Separate the two trajectories along the last dimension. Handle exact ties."""
    u, v = x.chunk(2, -1)
    a, b = y.chunk(2, -1)
    diff = u - v
    return torch.where(diff == 0, slope(u), (a - b) / diff)


def reciprocal(graph):
    src = graph.pre.astype(np.int64)
    dst = graph.post.astype(np.int64)
    keys = src * graph.n_nodes + dst
    require(len(np.unique(keys)) == len(keys), "parallel slots need explicit pairing")
    return (src != dst) & np.isin(dst * graph.n_nodes + src, keys)


def local_terms(p, v):
    r = p.readout
    dn = v.index_select(0, r.node_indices)
    rates = p.core.rates(dn)
    m = r(rates.T.contiguous())
    w = p._distribution(m).mode()[:, 1]
    coeff = (r.steer_means @ r.steer_weight) / r.rate_scale
    resp = secant(dn, rates, lambda z: torch.sigmoid(p.core.config.activation_beta * z))
    outer = secant(m[:, 1], w, lambda z: p.contract.omega_max * (1 - z.tanh().square()))
    a, b = w.chunk(2)
    # A zero contrast carries no signed credit for the absolute difference.
    delta = a - b
    jac = resp * coeff[:, None] * outer[None, :] * delta.sign()[None, :]
    return jac.double().numpy(), w.numpy()


def forward_differences(p, start, x, op, sources):
    """Keep substep response slopes and only the requested edge-source contrasts."""
    core = p.core
    v = start.T.contiguous()
    exp = -core.neural_dt / core.time_constants()[core.node_type, None]
    decay, update = exp.exp(), -exp.expm1()
    bias = core.bias[core.node_type, None]
    slopes = []
    rates = []
    costs = {}
    turns = []
    require(core.substeps == 5 and x.shape[0] == 20, "unexpected clock")
    for i, code in enumerate(x, 1):
        drive = p.projection(p.input_norm(code, p.encoder.enabled)).T.contiguous() + bias
        for _ in range(core.substeps):
            r = core.rates(v)
            slopes.append(
                secant(v, r, lambda z: torch.sigmoid(z * core.config.activation_beta)).numpy()
            )
            a, b = r.index_select(0, sources).chunk(2, -1)
            rates.append((a - b).numpy())
            v = decay * v + update * (drive + torch.sparse.mm(op.matrix, r))
        if i >= 5:
            jac, w = local_terms(p, v)
            costs[len(slopes)] = jac / 16
            turns.append(w)
    return (slopes, rates, costs, np.stack(turns), decay.double().numpy(), update.double().numpy())


def backward(flow, transpose, readout, start_delta, sources, targets, weights, groups):
    """Pull output differences through leak and signed recurrent current separately."""
    slopes, rates, costs, _, decay, update = flow
    adjoint = np.zeros_like(start_delta, dtype=float)
    edge = np.zeros((len(weights), len(groups)))
    for j in range(len(slopes) - 1, -1, -1):
        if j + 1 in costs:
            adjoint[readout] += costs[j + 1]
        incoming = update * adjoint
        for k, cols in enumerate(groups):
            # Sum path sensitivities for prioritization, not an additive partition.
            edge[:, k] += np.einsum("ij,ij->i", incoming[targets, cols], rates[j][sources, cols])
        adjoint = decay * adjoint + slopes[j] * (transpose @ incoming)
    for k, columns in enumerate(groups):
        edge[:, k] *= weights / start_delta[:, columns].shape[1]
    return (adjoint * start_delta).T, edge


def rank_edges(g, slots, values):
    """Order directed classes by signed contribution over reciprocal slots."""
    codes = g.type_index
    n = len(g.type_names)
    groups = codes[g.pre[slots]].astype(np.int64) * n + codes[g.post[slots]]
    keys, idx = np.unique(groups, return_inverse=True)
    score = np.bincount(idx, weights=values)
    selected = []
    for k in np.argsort(-score, kind="stable")[:3]:
        pre, post = divmod(int(keys[k]), n)
        ids = np.flatnonzero(idx == k)
        occupied = set()
        pairs = set()
        chosen = []
        for j in ids[np.argsort(-values[ids], kind="stable")]:
            slot = int(slots[j])
            i, h = int(g.pre[slot]), int(g.post[slot])
            if h in occupied or (h, i) in pairs:
                continue
            pairs.add((i, h))
            occupied.add(h)
            chosen.append(slot)
        selected.append(
            dict(
                source=str(g.type_names[pre]),
                recipient=str(g.type_names[post]),
                score=float(score[k]),
                available=len(ids),
                slots=chosen,
            )
        )
    return selected


def rank_cells(p, credit):
    g = p.graph
    motor = p.readout.node_indices.numpy()
    dn = set(g.type_index[motor].tolist())
    by_type = np.stack(
        [np.bincount(g.type_index, weights=row, minlength=len(g.type_names)) for row in credit]
    )
    order = np.argsort(-by_type.mean(0), kind="stable")
    nonmotor = [k for k in order if k not in dn][:3]
    descending = [k for k in order if k in dn][:1]
    top = []
    for k in nonmotor + descending:
        row = np.flatnonzero(g.type_index == k)
        if k in dn:
            require(np.isin(row, motor).all(), "mixed readout population")
        top.append(
            dict(
                name=str(g.type_names[k]),
                motor=k in dn,
                n=len(row),
                bodies=g.node_ids[row].tolist(),
                score=float(by_type[:, k].mean()),
            )
        )
    return top


@torch.no_grad()
def localize(p, start, x, reference):
    op = Perturbation.create(p)
    g = p.graph
    slots = np.flatnonzero(reciprocal(g))
    unique, sources = np.unique(g.pre[slots], return_inverse=True)
    original = np.empty(g.n_edges)
    original[op.layout.order] = op.matrix.values().numpy()
    mat = csr_matrix((original, (g.post, g.pre)), shape=(g.n_nodes, g.n_nodes))
    flow = forward_differences(p, start, x[:20], op, torch.as_tensor(unique.astype(np.int64)))
    forward_error = verify(flow[3], reference[5:21, :, 1])
    left, right = start.chunk(2, 0)
    diff = (left.double() - right.double()).T.numpy()
    require(diff.shape == (g.n_nodes, 40), "unregistered localization sample")
    groups = (slice(0, 20), slice(20, 40))
    credit, edge = backward(
        flow,
        mat.T.tocsr(),
        p.readout.node_indices.numpy(),
        diff,
        sources,
        g.post[slots],
        original[slots],
        groups,
    )
    a, b = np.split(reference[5:21, :, 1].astype(float), 2, axis=1)
    target = abs(a - b).mean(0)
    error = verify(credit.sum(1), target)
    result = dict(
        error=error,
        forward_error=forward_error,
        reciprocal=len(slots),
        cells=rank_cells(p, credit[:20]),
        edges=rank_edges(g, slots, edge[:, 0]),
    )
    return result, dict(cells=credit, edges=edge, slots=slots, measured=target)


def run(wave, clean, replay, memory, out):
    torch.set_num_threads(1)
    p = load_a3(wave)
    code, _, seeds = fixtures(p, clean, replay)
    report = read(memory / "summary.json")
    require(
        report["seed"] == seeds and file_sha256(memory / "responses.npz") == report["responses"],
        "inconsistent paired histories",
    )
    with np.load(memory / "responses.npz", allow_pickle=False) as z:
        base = z[report["mapping"]["sham"]]
    with torch.no_grad():
        starts, x = cue(p, code)
        result, arrays = localize(p, starts["both"], x, base)
    require(
        frozen_fingerprint(p) == report["parameters"]["frozen"]
        and fingerprint(changes(p)) == report["parameters"]["dynamics"],
        "changed A-3",
    )
    out.mkdir(parents=True, exist_ok=False)
    data = write_file(out / "credit.npz", lambda f: np.savez_compressed(f, **arrays))
    write_new(out / "ranking.json", dict(**result, digest=data, source=report["responses"]))
    print("max residual", result["error"], "eligible slots", result["reciprocal"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wave", "clean", "replay", "memory", "out"):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    run(opts.wave, opts.clean, opts.replay, opts.memory, opts.out)
