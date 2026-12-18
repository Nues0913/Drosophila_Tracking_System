"""Independent check of two directional gains on a frozen biological graph.

This is an offline numerical check at a fixed sensory operating point. It
solves the five-substep boundary condition directly, without decomposing the
input into harmonics. It never selects or emits a controller.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import expit


def voltage(weights, drive):
    """Return a steady state and its slope. Reject failure to converge."""
    current = np.asarray(drive, dtype=float)
    if weights.shape != (current.size, current.size) or current.ndim != 1 or current.size == 0:
        raise ValueError("inconsistent network dimensions")
    if not np.isfinite(weights.data).all() or not np.isfinite(current).all():
        raise ValueError("invalid network")
    x = current.copy()
    for _ in range(800):
        y = current + weights @ (0.1 * np.logaddexp(0.0, 10.0 * x))
        if not np.isfinite(y).all():
            break
        if np.max(np.abs(y - x)) < 1.0e-12:
            return y, expit(10.0 * y)
        x = y
    raise ArithmeticError("steady state did not converge")


def boundary(weights, tau, slope, source, frequency):
    """Solve K^5 x + injection = phase * x for the pre-sample membrane x."""
    n = weights.shape[0]
    tau, slope, source = [np.asarray(v) for v in (tau, slope, source)]
    if (
        n == 0
        or weights.shape != (n, n)
        or not all(v.shape == (n,) and np.isfinite(v).all() for v in (tau, slope, source))
        or not np.isfinite(weights.data).all()
        or np.any(tau <= 0.0)
        or np.any(slope < 0.0)
        or np.any(slope > 1.0)
        or not 0.0 <= frequency < 10.0
    ):
        raise ValueError("invalid response input")
    a = -np.expm1(-0.01 / tau)
    decay = 1.0 - a
    phase = np.exp(2j * np.pi * 0.05 * frequency)
    drive = a * source

    def cycle(x, inject):
        for _ in range(5):
            x = decay * x + a * (weights @ (slope * x))
            if inject:
                x += drive
        return x

    rhs = cycle(np.zeros(n, dtype=np.complex128), True)
    diag = phase - decay**5
    if np.any(abs(diag) < 1.0e-14):
        raise ValueError("singular preconditioner")
    operator = LinearOperator(
        (n, n), matvec=lambda x: phase * x - cycle(x, False), dtype=np.complex128
    )
    inverse = LinearOperator((n, n), matvec=lambda x: x / diag, dtype=np.complex128)
    x, info = gmres(operator, rhs, M=inverse, rtol=1.0e-12, atol=0.0, restart=30, maxiter=90)
    end = phase * x
    residual = np.max(np.abs(cycle(x, True) - end))
    if info or not np.isfinite(residual) or residual > 1.0e-9:
        raise ArithmeticError(f"unverified cycle {info}, residual {residual}")
    return end, float(residual)


def angular(weights, tau, current, projection, readout, bias, level, frequency):
    """Return steering responses to a log odor ratio and an antenna difference."""
    n = weights.shape[0]
    if (
        projection.shape != (n, 6)
        or readout.shape != (n,)
        or not np.isfinite(readout).all()
        or not np.isfinite(bias)
        or not np.isfinite(level)
        or level <= 0
    ):
        raise ValueError("invalid positive background or output")
    x, slope = voltage(weights, current)
    rate = 0.1 * np.logaddexp(0.0, 10 * x)
    angle = rate @ readout + bias
    scale = 1.5 * (1.0 - np.tanh(angle) ** 2)
    # At equal concentrations a bilateral perturbation preserves the average.
    # The shared receptor set points therefore have zero first-order change.
    r = level / (level + 0.3)
    f = r * (1 - r)
    signals = np.array([[0.25, f, -0.25, -f, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.5, -0.5]])
    out = []
    errors = []
    for column in signals:
        end, err = boundary(weights, tau, slope, projection @ column, frequency)
        out.append(scale * (readout @ (slope * end)))
        errors.append(err)
    return np.array(out), max(errors)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(path, checksum):
    if digest(path) != checksum:
        raise ValueError("incorrect evidence hash")
    records = {}
    with np.load(path, allow_pickle=False) as x:
        models = x["names"].tolist()
        if (
            not isinstance(models, list)
            or len(set(models)) != len(models)
            or not {"conflict", "vo"}.issubset(models)
        ):
            raise ValueError("wrong model roster")
        n = 8792
        edges = 185261
        pre = x["pre"]
        ptr = x["ptr"]
        if (
            pre.shape != (edges,)
            or ptr.shape != (n + 1,)
            or pre.dtype.kind != "i"
            or ptr.dtype.kind != "i"
            or ptr[0] != 0
            or ptr[-1] != edges
            or np.any(ptr < 0)
            or np.any(ptr > edges)
            or np.any(ptr[1:] < ptr[:-1])
            or np.any(pre < 0)
            or np.any(pre >= n)
        ):
            raise ValueError("invalid sparse layout")
        tau = x["tau"]
        weight = x["weight"]
        expected = x["expected"]
        if (
            tau.shape != (len(models), n)
            or weight.shape != (len(models), edges)
            or expected.shape != (len(models), 2, 2)
            or not np.isfinite(expected).all()
        ):
            raise ValueError("invalid comparison data")
        for i, tag in enumerate(models):
            w = csr_matrix((weight[i], pre, ptr), shape=(n, n))
            row = []
            for j, freq in enumerate((0.0, 0.25)):
                val, r = angular(
                    w,
                    tau[i],
                    x["current"],
                    x["projection"],
                    x["readout"],
                    float(x["bias"]),
                    0.24,
                    freq,
                )
                e = float(np.max(abs(val - expected[i, j])))
                if not np.isfinite(e) or e > 1.0e-7:
                    raise ValueError("disagreement with five-substep model")
                row.append(
                    dict(
                        hz=freq,
                        odor=[float(val[0].real), float(val[0].imag)],
                        antenna=[float(val[1].real), float(val[1].imag)],
                        cycle_error=r,
                        max_response_error=e,
                    )
                )
            records[tag] = row
            print(tag, max(rec["max_response_error"] for rec in row), flush=True)
    return dict(source=checksum, models=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.system, args.sha256)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
