"""Certificates for a collection-only linearization of the E1 response basis.

The LP is a finite model stored in binary64. An independent verifier checks
the witnesses as rational numbers without trusting the optimizer. None of
these bounds apply to the full nonlinear dynamics, or to episode outcomes.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from flytrack_core.contracts import file_sha256
from scipy.optimize import linprog

from scripts.v3.circuit_io import read, write_new
from scripts.v3.direct_train import BASIS
from scripts.v3.step2_report import require


def exact_dot(a, b):
    return sum(
        (Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a, b, strict=True)), Fraction(0)
    )


def feasible(A, b, x):
    """Check arbitrary binary64 halfspaces using integers with a shared exponent."""
    powers = [float(c).as_integer_ratio() for c in x]
    weights = [n for n, _ in powers]
    shifts = [d.bit_length() - 1 for _, d in powers]
    for row, bound in zip(A, b, strict=True):
        summands = []
        for j, a in enumerate(row):
            if a and weights[j]:
                n, d = float(a).as_integer_ratio()
                summands.append((n * weights[j], d.bit_length() - 1 + shifts[j]))
        n, d = float(bound).as_integer_ratio()
        summands.append((-n, d.bit_length() - 1))
        shift = max(k for _, k in summands)
        if sum(n << (shift - e) for n, e in summands) > 0:
            return False
    return True


def certify(g, A, b, point, multipliers):
    """Verify a primal, nonnegative dual and an explicit +/- 2.5 coordinate bound."""
    x = np.asarray(point, dtype=float)
    n = len(g)
    require(
        A.ndim == 2
        and A.shape == (len(b), n)
        and x.shape == (n,)
        and all(np.isfinite(t).all() for t in (g, A, b, x)),
        "invalid operator",
    )
    for e in np.r_[np.eye(n), -np.eye(n)]:
        require(np.any((A == e).all(1) & (b <= 2.5)), "coordinate bound missing")
    require(feasible(A, b, x), "infeasible proposed witness")
    require(
        all(
            type(j) is int and 0 <= j < len(b) and np.isfinite(y) and y >= 0.0
            for j, y in multipliers
        ),
        "invalid dual weights",
    )
    dual = [(j, Fraction(float(y))) for j, y in multipliers]
    residual = sum(
        abs(Fraction(float(v)) - sum(y * Fraction(float(A[i, j])) for i, y in dual))
        for j, v in enumerate(g)
    )
    lo = exact_dot(g, x)
    hi = sum(y * Fraction(float(b[i])) for i, y in dual) + Fraction(5, 2) * residual
    require(lo <= hi, "invalid bounds")
    return lo, hi


def witness(g, A, b, skip):
    """Constraint generation changes solver work only. The verifier checks every row."""
    sel = list(range(skip, len(A)))
    for _ in range(100):
        res = linprog(-g, A_ub=A[sel], b_ub=b[sel], bounds=[(None, None)] * len(g), method="highs")
        require(res.success, "infeasible or unresolved LP")
        scale = (A @ res.x) / b
        if scale.max() < 1 + 5.0e-7:
            break
        add = np.argsort(-scale)[:16]
        sel += sorted(set(j for j in add if scale[j] > 1 + 5.0e-7) - set(sel))
    require(scale.max() < 1 + 5.0e-7, "constraint generation unfinished")
    x = res.x / max(1.0, scale.max()) * (1.0 - 1.0e-8)
    dual = [(int(sel[i]), float(-val)) for i, val in enumerate(res.ineqlin.marginals) if val < 0]
    lo, hi = certify(g, A, b, x, dual)
    require(hi - lo < Fraction(1, 10000), "duality gap too large")
    return dict(
        primal=x.tolist(), dual=dual, lower=str(lo), upper=str(hi), lo=float(lo), hi=float(hi)
    )


def program(vectors, visible, speed, yaw, guarded):
    n, dim = vectors.shape
    A = np.r_[vectors, -vectors, np.eye(dim), -np.eye(dim)]
    b = np.r_[np.ones(2 * n), np.full(2 * dim, 2.5)]
    if guarded:
        guard = np.vstack([speed[visible], yaw[visible], yaw[~visible].mean(0, keepdims=True)])
        eps = np.r_[np.full(visible.sum(), 3.0), np.full(visible.sum(), 25.0), 5.0]
        A = np.r_[A, guard, -guard]
        b = np.r_[b, eps, eps]
    return A, b


def verify(root, certificate=None):
    f = root / "inputs/basis.npz"
    require(file_sha256(f) == BASIS, "incorrect biological axes")
    with np.load(f, allow_pickle=False) as archive:
        vectors = archive["vectors"].T
    with np.load(root / "records/linear-operator.npz", allow_pickle=False) as z:
        q = z["q"]
        vis = z["visible"]
        metrics = {
            k: z[k] for k in ("slow", "spread", "loss_spread", "conflict", "agreement", "absence")
        }
    require(q.shape == (88, 12) and vis.shape == (44,) and vis.sum() == 16, "invalid window counts")
    # The stored operator avoids BLAS-dependent changes to the exact certificate.
    with np.load(root / "records/prefix.npz", allow_pickle=False) as data, np.load(f) as basis:
        expected = data["J"] @ (vectors * basis["radius"][:, None])
        require(np.allclose(q, expected, rtol=1e-9, atol=1e-10), "wrong Jacobian")
        labels = data["groups"]
        expected_visible = np.array([("normal" in k or "noise" in k) for k in labels])
        require(np.array_equal(vis, expected_visible), "changed controls")
        v, o = q[::2] * 1000, q[1::2] * 1000

        def wind(name):
            return v[labels == "wind-" + name].mean(0)

        contrasts = {
            "slow": -v[~vis].mean(0),
            "spread": wind("weak") - wind("strong"),
            "loss_spread": wind("lost") - wind("strong"),
        }
        for name, group in (("conflict", "against"), ("agreement", "agree"), ("absence", "lost")):
            idx = labels == "wind-" + group
            y = data["teacher"][idx, :, 1].mean(1) - data["actor"][idx, -16:, 1].mean(1)
            contrasts[name] = ((y - y.mean()) / max(0.000001, y.std())) @ o[idx] / len(y)
        require(
            all(np.allclose(metrics[k], y, rtol=1e-6, atol=1e-6) for k, y in contrasts.items()),
            "wrong velocity or turn contrast",
        )
    result = {}
    for guarded in (False, True):
        A, b = program(vectors, vis, v, o, guarded)
        for k, g in metrics.items():
            key = k + "-" + str(guarded)
            if certificate is None:
                record = witness(g, A, b, 2 * len(vectors))
            else:
                record = certificate[key]
                lo, hi = certify(g, A, b, record["primal"], record["dual"])
                require(
                    str(lo) == record["lower"]
                    and str(hi) == record["upper"]
                    and lo <= hi
                    and hi - lo < Fraction(1, 10000)
                    and float(lo) == record["lo"]
                    and float(hi) == record["hi"],
                    "certificate mismatch",
                )
            result[key] = record
            print(key, record["lo"], record["hi"], flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--solve", type=Path, help="Optional fresh witness file")
    args = cli.parse_args()
    if args.solve:
        write_new(args.solve, verify(args.root))
    else:
        verify(args.root, read(args.root / "records/linear-response.json"))
