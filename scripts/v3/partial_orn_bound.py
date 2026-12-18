"""Static upper envelope for a fixed group of partially adapting ORNs.

This check removes all inhibitory inputs to build an upper envelope. It does
not replace signed weights in the policy or constrain any trained parameters.
It bounds activation inside the group, not downstream amplification or scores.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np

GRAPH = "f14ae59534f60bf4dafeaafa1c41ef50a8fb8be7a211054864158b43bce391d1"
DATA = {
    "freq-conflict": "a3c13e666955279a229c7c785c783ee4cd2c369f2bddf238e8a045aef76cc1b6",
    "freq-adjoint": "d2fa9f792b3472e148147ab600ecee63baab8b4cf4b54376cfa3007325033610",
    "harmonic-first": "369e0949257e65efa2b6f8f3da46ded6212b209b5e718cda7f511fc4601fc771",
}


def checked(file, digest):
    contents = file.read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError("checksum mismatch")
    with np.load(io.BytesIO(contents), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def product(n, edges, p):
    if len(p) != n:
        raise ValueError("invalid witness")
    totals = [F(0)] * n
    for i, j, x in edges:
        if not (0 <= i < n and 0 <= j < n and isinstance(x, F) and x >= 0):
            raise ValueError("invalid comparison edge")
        totals[i] += x * p[j]
    return totals


def witness(n, edges):
    """Find exact positive p with B p < p, even if some row sums exceed 1."""
    if n <= 0:
        raise ValueError("empty group")
    p = [F(1)] * n
    for _ in range(64):
        z = product(n, edges, p)
        rho = max(a / b for a, b in zip(z, p, strict=True))
        if rho < 1:
            return p, rho
        p = [a + 1 for a in z]
    raise ArithmeticError("comparison inconclusive")


def bounds(limit, count=32):
    """Upper bounds at membrane x <= -limit, using positive Taylor terms."""
    require(isinstance(limit, F) and limit > 0 and count > 0, "invalid negative threshold")
    term = F(1)
    series = term
    for k in range(1, count + 1):
        term *= 10 * limit / k
        series += term
    # softplus_beta(x) <= exp(10*x)/10 and sigmoid(10*x)=1/(1+exp(-10*x)).
    return 1 / (10 * series), 1 / (1 + series)


def validate(n, edges, p, drive, limit):
    require(n > 0 and len(p) == len(drive) == n, "dimension mismatch")
    require(all(isinstance(v, F) and v > 0 for v in p), "positive rational weights needed")
    q = product(n, edges, p)
    require(all(x < y for x, y in zip(q, p, strict=True)), "contraction not established")
    rate, slope = bounds(limit)
    require(all(isinstance(b, F) for b in drive), "rational current required")
    total = product(n, edges, [rate] * n)
    headroom = min(-limit - c - b for c, b in zip(drive, total, strict=True))
    require(headroom > 0, "threshold does not bound the positive feedback")
    return rate, slope, headroom


def outward(x, digits=12):
    unit = 10**digits
    numerator = -((-x.numerator * unit) // x.denominator)
    text = f"{numerator // unit}.{numerator % unit:0{digits}d}"
    require(x >= 0 and F(text) >= x, "invalid upward rounding")
    return text


def verify(graph_path, folder):
    G = checked(graph_path, GRAPH)
    d = checked(folder / "freq-conflict.npz", DATA["freq-conflict"])
    f = checked(folder / "freq-adjoint.npz", DATA["freq-adjoint"])
    a = checked(folder / "harmonic-first.npz", DATA["harmonic-first"])
    pre, post, count = G["pre"], G["post"], G["synapse_count"]
    types = G["type_names"][G["type_index"]]
    nodes = np.flatnonzero(types == "ORN_VA2")
    n = len(nodes)
    require(len(types) == 8792 and n == 74, "wrong input cell type")
    P = d["channels"]
    require(np.array_equal(nodes, np.flatnonzero((P[:, [1, 3]] != 0).any(1))), "wrong input map")
    require(
        not np.any(P[nodes][:, [0, 2, 4, 5]])
        and np.all(P[nodes][:, [1, 3]] >= 0.0)
        and np.all(np.count_nonzero(P[nodes], axis=1) == 1),
        "wrong input sign or overlap",
    )
    require(
        np.array_equal(a["pre"], pre)
        and np.array_equal(np.repeat(np.arange(len(types)), np.diff(a["ptr"])), post),
        "edge order differs",
    )
    require(np.array_equal(a["projection"], P) and a["names"][0] == "vo", "reference mismatch")
    selected = np.isin(post, nodes)
    body = selected & np.isin(pre, nodes)
    require(np.array_equal(body, selected & (G["sign"][pre] > 0)), "external excitation")
    require((count > 0).all() and np.all(np.floor(count) == count), "invalid contacts")
    require(
        np.all(a["weight"][:, body] > 0) and np.all(a["weight"][:, selected & ~body] < 0),
        "edge signs changed",
    )
    _, label = np.unique(G["edge_type_pairs"], axis=0, return_inverse=True)
    classes = np.unique(label[body])
    frozen = np.flatnonzero((f["low"] == 0) & (f["high"] == 0))
    require(
        len(frozen) == 52 and len(classes) == 2 and not np.isin(classes, frozen).any(),
        "cannot assume a single softplus on each of the two labels",
    )
    den = [0] * len(types)
    for j, c in zip(post.tolist(), count.tolist(), strict=True):
        den[j] += int(c)
    at = {int(v): i for i, v in enumerate(nodes)}
    edges = []
    base = []
    gain = F(19, 10)
    for idx in np.flatnonzero(body):
        i, j = int(post[idx]), int(pre[idx])
        scale = F(int(count[idx]), den[i])
        base.append(F(float(a["weight"][0, idx])) / scale)
        require(max(F(float(w)) for w in a["weight"][:, idx]) <= gain * scale, "archived gain")
        edges.append((at[i], at[j], gain * scale))
    require(max(base) + F(751, 1000) < gain, "reference envelope too narrow")
    p, rho = witness(n, edges)
    records = []
    for j, threshold in enumerate((F(127, 100), F(118, 100), F(54, 100))):
        drive = [F(float(c)) for c in d["drive"][j, nodes]]
        rate, slope, margin = validate(n, edges, p, drive, threshold)
        records.append(
            dict(
                level=float(d["stimulus"][j]),
                max_drive=float(max(drive)),
                voltage_le=str(-threshold),
                rate_le=outward(rate),
                slope_le=outward(slope),
                positive_slack=str(margin),
            )
        )
    return dict(
        graph=GRAPH,
        source=DATA,
        n=n,
        within=len(edges),
        inhibitory=int((selected & ~body).sum()),
        profiles=a["names"].tolist(),
        labels=classes.tolist(),
        reference_max_gain=outward(max(base)),
        assumed_gain_max=str(gain),
        max_row=outward(max(product(n, edges, [F(1)] * n))),
        witness=list(map(str, p)),
        weighted_ratio_le=outward(rho),
        levels=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = verify(args.graph, args.raw)
    with args.out.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
