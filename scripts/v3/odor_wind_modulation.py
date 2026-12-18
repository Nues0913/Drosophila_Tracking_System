"""Offline finite changes in wind response between two constant odor levels.

This diagnostic differentiates only the original signed, five-substep model.
Its adjoint has a regular transpose.  It is not a Hermitian adjoint because
the identity to check is bilinear in two complex frequency responses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from scripts.v3.check_wind_response import boundary, voltage


@dataclass(frozen=True)
class Response:
    slope: np.ndarray
    membrane: np.ndarray
    backwards: np.ndarray
    latent: complex
    multiplier: float
    residual: float

    @property
    def physical(self) -> complex:
        return self.multiplier * self.latent


@dataclass(frozen=True)
class Modulation:
    # The two arrays have units of steering rate per unit antenna difference.
    contributions: np.ndarray
    order_difference: np.ndarray
    saturation: complex
    target: complex
    residual: float


def adjoint(weights, tau, d, readout, hz):
    """Reverse one held frame, including the periodic boundary condition."""
    # K.T v = (1-a)*v + d*W.T(a*v)
    n = d.size
    a = -np.expm1(-0.01 / tau)
    decay = 1.0 - a
    phase = np.exp(2j * np.pi * 0.05 * hz)
    transpose = weights.T.tocsr()

    def propagate(v):
        for _ in range(5):
            v = decay * v + d * (transpose @ (a * v))
        return v

    def matvec(v):
        return phase * v - propagate(v)

    diag = phase - decay**5
    if np.any(abs(diag) < 1e-14):
        raise ArithmeticError("singular reverse preconditioner")
    operator = LinearOperator((n, n), matvec=matvec, dtype=np.complex128)
    inverse = LinearOperator((n, n), matvec=lambda v: v / diag, dtype=np.complex128)
    rhs = phase * d * readout
    x, info = gmres(operator, rhs, M=inverse, rtol=2e-13, atol=0.0, restart=30, maxiter=120)
    residual = float(np.max(abs(operator @ x - rhs)) / max(1.0, float(np.max(abs(rhs)))))
    if info or not np.isfinite(residual) or residual > 1e-9:
        raise ArithmeticError(f"incomplete reverse boundary {info}, residual {residual}")
    out = np.empty((6, n), dtype=complex)
    out[5] = readout
    for k in range(4, -1, -1):
        out[k] = transpose @ (a * x)
        x = decay * x + d * out[k]
    return out, residual


def prepare(weights, tau, drive, readout, bias, source, hz):
    """Linearize at the fixed current and keep all five intermediate states."""
    n = weights.shape[0]
    drive, tau, readout, source = (
        np.asarray(x, dtype=float) for x in (drive, tau, readout, source)
    )
    if (
        not all(v.shape == (n,) and np.isfinite(v).all() for v in (drive, tau, readout, source))
        or not np.isfinite(bias)
        or not 0.0 <= hz < 10.0
    ):
        raise ValueError("invalid modulation input")
    x, d = voltage(weights, drive)
    end, gap = boundary(weights, tau, d, source, hz)
    phase = np.exp(2j * np.pi * 0.05 * hz)
    a = -np.expm1(-0.01 / tau)
    trace = np.empty((6, n), complex)
    trace[0] = end / phase
    for t in range(5):
        trace[t + 1] = (1.0 - a) * trace[t] + a * (source + weights @ (d * trace[t]))
    elapsed = float(np.max(abs(trace[5] - end)))
    backwards, residual = adjoint(weights, tau, d, readout, hz)
    u = float(readout @ (0.1 * np.logaddexp(0.0, 10.0 * x)) + bias)
    latent = complex((d * readout) @ end)
    multiplier = float(1.5 * (1.0 - np.tanh(u) ** 2))
    error = max(gap, elapsed, residual)
    if (
        not np.isfinite(error)
        or error > 1.0e-8
        or not np.isfinite(backwards).all()
        or not np.isfinite(latent)
        or not np.isfinite(u)
    ):
        raise ArithmeticError("invalid linear response")
    return Response(d, trace, backwards, latent, multiplier, error)


def difference(before: Response, after: Response) -> Modulation:
    """Two resolvent identities, symmetrized. Their sums must agree."""
    if before.membrane.shape != after.membrane.shape:
        raise ValueError("unequal response dimensions")
    change = after.slope - before.slope
    a = change * np.sum(after.backwards * before.membrane, axis=0)
    b = change * np.sum(before.backwards * after.membrane, axis=0)
    delta = after.latent - before.latent
    transfer = 0.5 * (after.multiplier + before.multiplier)
    body = transfer * 0.5 * (a + b)
    order = transfer * 0.5 * (a - b)
    saturation = 0.5 * (after.latent + before.latent) * (after.multiplier - before.multiplier)
    total = after.physical - before.physical
    residual = float(
        max(abs(a.sum() - delta), abs(b.sum() - delta), abs(body.sum() + saturation - total))
    )
    if not np.isfinite(residual) or residual > 1e-8:
        raise ArithmeticError(f"inconsistent forward and reverse responses, residual {residual}")
    return Modulation(body, order, saturation, total, residual)
