"""How much proximity and relative motion can be inferred from D3 observations?

An offline diagnostic of the Wind world's mean plume, with no learned state,
control output or deployment entry point. Source location is integrated out.
Only score_fold accesses any of the kinematic labels in the recording.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DT = 0.05
MASS = 0.03
WIND = 0.5
SOURCE = 0.2
DIFFUSION = 0.04
NOSE = 0.15
HALF = 0.06
THRESHOLD = 0.001
DX = 0.10
DY = 0.045
LOG_X = np.arange(-130, 41) * DX
LOG_Y = np.arange(-100, 101) * DY
TWOPI = 2 * np.pi


def filament_sum(p, velocity, ages):
    """Bilateral expected concentration, with a finite lifetime and initial width.

    p is the source position relative to the *nose midpoint*. velocity is
    wind velocity minus source velocity. Both are in the current body frame.
    """
    p, velocity, ages = (np.asarray(a, dtype=float) for a in (p, velocity, ages))
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or velocity.shape != p.shape
        or ages.ndim != 1
        or not len(ages)
        or (ages < 0).any()
        or not all(np.isfinite(a).all() for a in (p, velocity, ages))
    ):
        raise ValueError("invalid filament geometry")
    x, y = p.T
    u, v = velocity.T
    var = 0.10**2 + 2 * DIFFUSION * ages

    def sample(offset):
        sq = (x[:, None] + u[:, None] * ages) ** 2
        sq += (y[:, None] + v[:, None] * ages - offset) ** 2
        sq *= -0.5 / var
        return np.exp(sq, out=sq) @ (MASS / (TWOPI * var))

    return sample(HALF), sample(-HALF)


@dataclass(frozen=True)
class Proximity:
    mass: np.ndarray
    near: np.ndarray
    total: int
    kept: int

    def __post_init__(self):
        if (
            self.mass.ndim != 3
            or self.mass.shape[0] < 2
            or self.mass.shape[1:] != (len(LOG_X), len(LOG_Y))
            or self.mass.shape != self.near.shape
            or not (0 < self.kept <= self.total)
            or not np.isfinite(self.mass).all()
            or not np.isfinite(self.near).all()
            or (self.near < 0).any()
            or (self.mass < self.near).any()
        ):
            raise ValueError("inconsistent evidence table")

    def sense(self, odor, code):
        """Interpolate a proximity cue. Invalid or unsupported samples abstain."""
        from scipy.ndimage import map_coordinates

        odor = np.asarray(odor)
        code = np.asarray(code)
        if (
            odor.ndim < 2
            or odor.shape[-1] != 2
            or code.shape != (*odor.shape[:-1], 298)
            or not np.isfinite(odor).all()
            or (odor < 0).any()
            or not np.isfinite(code[..., [292, 293, 296, 297]]).all()
        ):
            raise ValueError("invalid observation")
        supported = (
            (odor.max(axis=-1) > THRESHOLD)
            & (odor.min(axis=-1) > 0)
            & (code[..., 296:298] > 0.5).all(-1)
            # Abstain where a zero vector has no well-defined incoming direction.
            & (code[..., 292:294] != 0).any(-1)
        )
        left, right = np.log(odor[supported].astype(float)).T
        wl, wr = code[..., 292:294][supported].astype(float).T
        w = np.arctan2(wl - wr, wl + wr)
        where = np.stack(
            [
                w * len(self.mass) / TWOPI,
                (0.5 * (left + right) - LOG_X[0]) / DX,
                (left - right - LOG_Y[0]) / DY,
            ]
        )
        limits = np.array(self.mass.shape[1:])[:, None] - 1
        inside = ((where[1:] >= 0) & (where[1:] <= limits)).all(0)

        # Only the first coordinate is periodic. Discard out-of-range
        # indices in the other two coordinates before accepting results.
        def interp(q):
            return map_coordinates(q, where, order=1, mode="grid-wrap", prefilter=False)

        a = interp(self.mass)
        b = interp(self.near)
        used = inside & (a > 1.0e-9)
        live = np.zeros_like(supported)
        live[supported] = used
        score = np.zeros(live.shape, dtype=float)
        score[live] = b[used] / a[used]
        return score, live


def quadrature(*, nwind=96, ndist=60, nbearing=64, nmotion=8):
    """Integrate an observation kernel over fixed priors, independently of D3."""
    from scipy.ndimage import gaussian_filter

    if (
        min(nwind, ndist, nbearing, nmotion) < 2
        or nwind % 2
        or nbearing % 2
        or nmotion % 2
        or ndist % 15
    ):
        raise ValueError("need a mirror-symmetric grid with the fixed range cutoff")
    ages = np.arange(DT, 20, 0.1)
    d, beta, phi = [
        q.ravel()
        for q in np.meshgrid(
            0.25 + 3 * (0.5 + np.arange(ndist)) / ndist,
            TWOPI * (0.5 + np.arange(nbearing)) / nbearing,
            TWOPI * (0.5 + np.arange(nmotion)) / nmotion,
            indexing="ij",
        )
    ]
    p = np.stack((d * np.cos(beta) - NOSE, d * np.sin(beta)), axis=-1)
    velocity = SOURCE * np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    shape = (nwind, len(LOG_X), len(LOG_Y))
    mass = np.zeros(shape, dtype=np.float32)
    near = np.zeros_like(mass)
    for j in range(nwind // 2 + 1):
        alpha = TWOPI * j / nwind
        # The measured wind direction is where the wind comes from.
        flow = -WIND * np.array([np.cos(alpha), np.sin(alpha)])
        parts = []
        for a in range(0, len(d), 2048):
            k = slice(a, a + 2048)
            parts.append(filament_sum(p[k], flow - velocity[k], ages))
        left, right = (np.log(np.concatenate(col)) for col in zip(*parts, strict=True))
        ix = np.rint((0.5 * (left + right) - LOG_X[0]) / DX).astype(int)
        iy = np.rint((left - right - LOG_Y[0]) / DY).astype(int)
        inside = (ix >= 0) & (ix < len(LOG_X)) & (iy >= 0) & (iy < len(LOG_Y))
        for dest, mask in ((mass, inside), (near, inside & (d < 0.65))):
            np.add.at(dest[j], (ix[mask], iy[mask]), 1.0)
            if j in (0, nwind // 2):
                if not np.array_equal(dest[j], dest[j, :, ::-1]):
                    raise ArithmeticError("asymmetric prior")
            else:
                dest[-j] = dest[j, :, ::-1]
    kept = int(mass.sum(dtype=float))
    for q in (mass, near):
        gaussian_filter(
            q,
            sigma=(0.1 * nwind / TWOPI, 0.5 / DX, 0.18 / DY),
            mode=("wrap", "constant", "constant"),
            truncate=5.0,
            output=q,
        )
    return Proximity(mass, near, nwind * len(d), kept)


def past(x, n):
    """Trailing mean. Only combine with a full n-step support mask."""
    if n < 1:
        raise ValueError("invalid history")
    z = np.cumsum(x, axis=0, dtype=float)
    z[n:] -= z[:-n].copy()
    return z / n


def balanced_auc(value, yes, no):
    """Each class gives equal total weight to its contributing episodes."""
    if (
        value.ndim != 2
        or value.shape != yes.shape
        or value.shape != no.shape
        or yes.dtype != bool
        or no.dtype != bool
        or (yes & no).any()
        or not np.isfinite(value[yes | no]).all()
    ):
        raise ValueError("invalid or overlapping observations")

    def obs(mask):
        n = mask.sum(axis=0)
        idx = np.nonzero(mask)[1]
        return value[mask].astype(float), 1.0 / n[idx]

    y, u = obs(yes)
    z, v = obs(no)
    if not len(y) or not len(z):
        return None
    order = np.argsort(z)
    z = z[order]
    freq = np.r_[0.0, v[order].cumsum()]
    freq /= freq[-1]
    ranks = 0.5 * (
        freq[np.searchsorted(z, y, side="left")] + freq[np.searchsorted(z, y, side="right")]
    )
    return float(ranks @ u / u.sum())


def measure(value, positive, negative):
    within = []
    for j in range(value.shape[1]):
        i = slice(j, j + 1)
        a = positive[:, i]
        b = negative[:, i]
        if min(a.sum(), b.sum()) >= 5:
            within.append(balanced_auc(value[:, i], a, b))

    def counts(mask):
        n = mask.sum(0)
        episodes = n > 0
        flags = (mask & (value >= 0.7)).sum(0)
        return dict(
            n=int(n.sum()),
            episodes=int(episodes.sum()),
            flag=float((flags[episodes] / n[episodes]).mean()) if episodes.any() else None,
        )

    return dict(
        positive=counts(positive),
        negative=counts(negative),
        auc=balanced_auc(value, positive, negative),
        matched=float(np.mean(within)) if within else None,
        paired=len(within),
    )


def score_fold(meta, data, model):
    code = data["code"].numpy()
    odor = data["raw_odor"].numpy()
    score, support = model.sense(odor, code)
    values = {
        "raw": odor.mean(-1).astype(float),
        "orn": 0.5 * (code[..., 289] + code[..., 291]).astype(float),
        "inferred": score,
    }
    active = data["live"].numpy() & data["occluded"].numpy() & (data["case"].numpy() != 3)
    usable = active & support & (data["case"].numpy() == 1)
    # Outcomes are read only here. The maps above never take a position or a velocity.
    d, b, closing, outward = data["kinematics"].numpy().transpose(2, 0, 1)
    near = active & (d < 0.65) & (closing > 0)
    chase = active & (d >= 1.2) & (d < 2) & (np.abs(b) < np.pi / 4) & (outward > 0)
    mid = (d >= 0.45) & (d < 1.6)
    rates = {}
    for k, v in values.items():
        smooth = past(v, 5)
        full = past(usable, 5) > 0.99999
        item = {
            "now": measure(v, usable & near, usable & chase),
            "smooth": measure(smooth, full & near, full & chase),
        }
        for n in (10, 20):
            ok = mid & (past(usable, n + 5) > 0.99999)
            diff = smooth - np.roll(smooth, n, axis=0)
            item[f"d{n}"] = measure(diff, ok & (closing > 0.04), ok & (closing < -0.04))
        rates[k] = item
    return dict(
        archive=meta["sha256"],
        rates=rates,
        steps=int(active.sum()),
        used=int(usable.sum()),
        near=int(near.sum()),
        chase=int(chase.sum()),
        near_used=int((usable & near).sum()),
        chase_used=int((usable & chase).sum()),
    )


def study(clean):
    from scripts.v3.temporal_data import source

    model = quadrature()
    rows = []
    for index in (1, 2, 3, 4):
        meta, record = source(clean, f"c{index}wind", stop=1200)
        rows.append(score_fold(meta, record, model))
        del record
    return dict(total=model.total, kept=model.kept, folds=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--clean", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    summary = study(args.clean)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(summary, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
    print("Checked the four training collections", summary["total"], summary["kept"])
