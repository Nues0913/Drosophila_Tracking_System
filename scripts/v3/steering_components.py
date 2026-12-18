"""Attribute a two-by-two sensory exchange at the fixed V3 DN readout.

All arrays are saved measurements. This offline analysis cannot send motor
commands. It describes the transformation from paired firing rates to angular
velocity, with no inference about the effect of silencing a neuron in vivo.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

GRAPH = "f14ae59534f60bf4dafeaafa1c41ef50a8fb8be7a211054864158b43bce391d1"
GROUPS = ("DNa01", "DNa02", "DNa03", "DNb05", "DNp09")
READOUT = "70e16c5a9cb8c590bcc26a8470b4af7459ee94151c1f3560daffbdbd8c7e0508"
# Exact coefficient arrays recovered from the frozen seed-1 controller.
COEFFICIENTS = {
    "B": "5ee861053cb4b1b2b0ee774bdc5028ec89336a3aa53dfb3e524dc9b8223692ca",
    "rmu": "6901ed99ca04a49ebd0fc23cb50aba4ee89d4b2fcd88d5b5bd9ed0530688af35",
    "scale": "9dee86b420bf1485d595957d5e8b58e4a4bdec398673ed95026826d5ca6afabd",
    "bias": "2395c72c3a0f69b067868c7a9317b94a410b40cbe67b4bdecb43a38b3cc2141d",
}


def demand(ok, message):
    if not ok:
        raise ValueError(message)


def check(path, expected):
    with path.open("rb") as f:
        demand(hashlib.file_digest(f, "sha256").hexdigest() == expected, "changed source")


def readout_pairs(root: Path) -> tuple[tuple[int, int], ...]:
    """Map original MaleCNS body identifiers to the sorted DN output axis."""
    graph = root / "data/subgraphs/v2_cx_lat/graph.npz"
    config = root / "configs/v2/model/readout_bilateral_dn.yaml"
    check(graph, GRAPH)
    check(config, READOUT)
    records = yaml.safe_load(config.read_text(encoding="utf-8"))["types"]
    by_type = {v["type"]: v for v in records}
    with np.load(graph, allow_pickle=False) as z:
        ids = z["node_ids"]
        classes = z["type_names"][z["type_index"]]
        sides = z["side"]
    rows = []
    for key in GROUPS:
        for side, code in [("left", -1), ("right", 1)]:
            where = np.flatnonzero(ids == by_type[key][side + "_body_id"])
            demand(len(where) == 1, "body identifier")
            k = int(where[0])
            demand(classes[k] == key and sides[k] == code, "cell identity")
            rows.append(k)
    order = sorted(rows)
    demand(len(set(order)) == 10, "overlapping groups")
    return tuple(
        (order.index(a), order.index(b)) for a, b in zip(rows[::2], rows[1::2], strict=True)
    )


def finite(a):
    v = np.asarray(a, dtype=np.float64)
    demand(np.isfinite(v).all(), "non-finite measurement")
    return v


def tanh_slope(x, y):
    """Divided difference, including equal and saturated endpoints."""
    x, y = finite(x), finite(y)
    demand(x.shape == y.shape, "endpoints must match")
    d = abs(x - y)
    a, b = abs(x), abs(y)
    # sinh(d)/(d cosh(x) cosh(y)), with no positive exponential.
    exponent = np.where((x < 0) == (y < 0), -2 * np.minimum(a, b), 0.0)
    rate = np.divide(-np.expm1(-2 * d), d, out=np.full_like(d, 2.0), where=d != 0.0)
    return 2 * np.exp(exponent) * rate / ((1 + np.exp(-2 * a)) * (1 + np.exp(-2 * b)))


@dataclass(frozen=True)
class Components:
    # One row per original sample. Both contribution arrays retain the five
    # pairs in GROUPS order. The other arrays have no neuron dimension.
    common: np.ndarray
    odor: np.ndarray
    wind: np.ndarray
    interaction: np.ndarray
    error: float


def attribute(logits, bias, observed):
    """O and W are main effects along the two edges for each modality.

    Condition order: natural, odor exchanged, wind exchanged, both exchanged.
    Differences are taken from the natural orientation of that modality to
    the exchanged one. Only measured endpoints enter the computation.
    """
    a = finite(logits)
    y = finite(observed)
    b = finite(bias)
    demand(
        b.ndim == 0 and a.ndim >= 2 and len(a) == 4 and a.shape[-1] == len(GROUPS),
        "four conditions, five pairs",
    )
    demand(a.shape[:-1] == y.shape and y.size > 0, "command shape")
    demand((abs(a) < 1e6).all() and abs(float(b)) < 1e6, "unphysical logit")
    z = a.sum(-1) + b
    cmd = 1.5 * np.tanh(z)
    err = float(np.max(abs(cmd - y)))
    demand(err < 2.0e-6, "readout discrepancy")

    def link(i, j):
        return 1.5 * tanh_slope(z[i], z[j])[..., None] * (a[i] - a[j])

    odor = 0.25 * (link(0, 1) + link(2, 3))
    wind = 0.25 * (link(0, 2) + link(1, 3))
    common = cmd.mean(0)
    cross = 0.25 * (cmd[0] - cmd[1] - cmd[2] + cmd[3])
    for k in range(4):
        sign_o = -1 if k & 1 else 1
        sign_w = -1 if k & 2 else 1
        rebuilt = common + sign_o * odor.sum(-1) + sign_w * wind.sum(-1) + sign_o * sign_w * cross
        demand(np.max(abs(rebuilt - cmd[k])) < 1.0e-9, "incomplete contribution")
    return Components(common, odor, wind, cross, err)


def replay(path: Path, expected: str, root: Path):
    """Validate a compact offline trajectory against the seed-1 fixed readout."""
    ids = readout_pairs(root)
    check(path, expected)
    with np.load(path, allow_pickle=False) as f:
        demand(len(f.files) == 6 and set(f.files) == {"y", "dn", *COEFFICIENTS}, "measurement keys")
        for key, h in COEFFICIENTS.items():
            v = f[key]
            demand(
                v.dtype == np.dtype("<f8") and hashlib.sha256(v.tobytes()).hexdigest() == h,
                "readout modified",
            )
        rates = finite(f["dn"])
        y = finite(f["y"])
        demand(rates.shape == (4, 760, 40, 10) and y.shape == (4, 760, 40, 2), "trajectory shape")
        demand(
            f["B"].shape == (10, 2)
            and f["rmu"].shape == f["scale"].shape == (10,)
            and f["bias"].shape == (2,),
            "coefficient dimensions",
        )
        z = (rates - f["rmu"]) / f["scale"]
        influence = z * f["B"][:, 1]
        pairs = np.stack([influence[..., i] + influence[..., j] for i, j in ids], axis=-1)
        return attribute(pairs, f["bias"][1], y[..., 1])
