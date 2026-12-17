"""Certify a bound on the effect of a past sensory drive on the ten-DN readout.

No inference or controller changes. The mathematical model uses the binary32
weight values and time constants reconstructed on CPU as exact constants, an
ideal softplus, exact arithmetic and a 10 ms exponential-Euler neural step.
The interval arithmetic here is integer and always rounds toward larger bounds.
"""

import argparse
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

# Weight entries and decay factors are upper-rounded at 2^-31.
# States are upper bounds in units of 2^-26 times the seed-current difference.
GRID = 1 << 31
STATE = 1 << 26
MAXIMUM = (1 << 63) - 1
COLUMNS = ("odor", "wind")
TICKS = (0, 25, 50, 100, 200, 400, 800, 1000, 1500, 2000, 2500, 3000)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def decay_grid(tau):
    """Alternating terms 0..14 and 0..15 enclose exp(-0.01/tau)."""
    x = F(1, 100) / F(float(tau))
    require(0 < x <= 1, "time constant below the neural step")
    total = term = F(1)
    for i in range(1, 15):
        term *= -x / i
        total += term
    lower = total - x * term / 15
    return math.ceil(total * GRID), math.ceil((1 - lower) * GRID)


def outward(x):
    """Integer ceil(x/GRID) for non-negative numerators, with checked headroom."""
    require(0 <= int(x.min()) and int(x.max()) <= MAXIMUM - GRID, "invalid interval numerator")
    return (x + (GRID - 1)) // GRID


def nonnegative_matrix(rows, cols, weights, size):
    """Build an upper matrix. Power-of-two scaling is exact for finite float32."""
    w = np.abs(np.asarray(weights))
    require(w.dtype == np.float32 and np.all(np.isfinite(w)), "expected binary32 weights")
    require(len(rows) == len(cols) == len(w) > 0 and size > 0, "empty or misaligned edges")
    require(w.ndim == 1 and w.max() < 16, "unexpected synaptic weights")
    bins = np.ceil(w.astype(np.float64) * GRID).astype(np.int64)
    require(len(bins) * int(bins.max()) < MAXIMUM, "possible row-sum overflow")
    a = csr_matrix((bins, (rows, cols)), shape=(size, size), dtype=np.int64)
    return a, int(np.asarray(a.sum(axis=1)).max())


def recurrent(a, row_sum, v):
    require(v.dtype == np.int64 and v.min() >= 0, "states must be nonnegative integers")
    require(row_sum * int(v.max()) <= MAXIMUM - GRID, "possible sparse overflow")
    return outward(a @ v)


def invariant(a, row_sum, drive):
    """All finite histories starting at identical central voltage lie inside this box."""
    require(drive.min() >= 0 and drive.max() <= STATE, "out of range")
    box = np.zeros_like(drive)
    for n in range(1, 1025):
        nxt = recurrent(a, row_sum, box) + drive
        if np.all(nxt <= box):
            return box, n
        box = nxt
    raise ValueError("no comparison certificate, not evidence of instability")


def propagate(a, row_sum, decay, update, v, drive=None):
    weighted = recurrent(a, row_sum, v)
    if drive is not None:
        require(
            drive.dtype == v.dtype
            and drive.shape == v.shape
            and 0 <= drive.min()
            and drive.max() <= STATE,
            "bad drive",
        )
        weighted = weighted + drive
    upper = int(v.max()) * int(decay.max()) + int(weighted.max()) * int(update.max())
    require(upper <= MAXIMUM - GRID, "possible convex-step overflow")
    return outward(decay * v + update * weighted)


def exact_lipschitz(readout, name):
    """Outward readout coefficients, no dot-product cancellation assumed."""
    means = getattr(readout, name + "_means").tolist()
    w = getattr(readout, name + "_weight").tolist()
    scale = readout.rate_scale.tolist()
    factor = {"speed": F(1, 8), "steer": F(3, 2)}[name]
    require(min(scale) > 0, "invalid DN denominator")
    return [
        factor * abs(sum(F(a) * F(b) for a, b in zip(row, w, strict=True))) / F(s)
        for row, s in zip(means, scale, strict=True)
    ]


def ceiling(coefficients, dn):
    total = sum(x * int(z) for x, z in zip(coefficients, dn, strict=True)) / STATE
    return math.ceil(total * 10**9)


@torch.no_grad()
def certify(policy):
    from flytrack_v2.model.sensory import InputNorm
    from flytrack_v3.circuit import GRAPH, check_anatomy, frozen_fingerprint

    check_anatomy(policy)
    r, core, p = policy.readout, policy.core, policy.projection
    require(
        core.n_nodes == 8792 and core.neural_dt == 0.01 and core.substeps == 5, "different core"
    )
    require(policy.contract.v_max == 0.5 and policy.contract.omega_max == 1.5, "different actions")
    require(
        type(policy.input_norm) is InputNorm and p.layout == policy.input_norm.layout,
        "altered input map",
    )
    require(set(p.seed_validity.tolist()) == {0, 1, 2, 3}, "incorrect groups")
    slots = p.source_index
    first = len(p.rf_eye)
    require(
        bool((slots >= 0).all()) and bool((slots < first + 9).all()), "invalid projection indices"
    )
    require(
        torch.equal(p.seed_validity == 2, (slots >= first) & (slots < first + 6))
        and torch.equal(p.seed_validity == 3, slots >= first + 6),
        "seed indices and modalities disagree",
    )
    require(
        torch.equal(
            core.csr.rows.to(torch.int64),
            torch.repeat_interleave(torch.arange(core.n_nodes), core.csr.crow.diff().long()),
        )
        and int(core.csr.crow[0]) == 0,
        "invalid CSR order",
    )
    weights = core.weight_values().numpy()
    tau = core.time_constants().numpy()
    idx = core.node_type.numpy()
    require(len(weights) == 185261 and tau.dtype == np.float32, "different graph or dtype")
    a, row_sum = nonnegative_matrix(
        core.csr.rows.numpy(), core.csr.columns.numpy(), weights, core.n_nodes
    )
    coeffs = np.asarray([decay_grid(t) for t in tau], dtype=np.int64)[idx]
    require(coeffs.min() > 0 and coeffs.max() <= GRID, "invalid decay")
    currents = np.zeros((core.n_nodes, 2), dtype=np.int64)
    counts = []
    for group in (2, 3):
        pick = p.seed_indices[p.seed_validity == group].numpy()
        currents[pick, group - 2] = STATE
        counts.append(len(pick))
    require(counts == [148, 115], "different odor or wind population")
    dn = r.node_indices.numpy()
    require(len(set(dn)) == 10, "incorrect DN readout")
    coeff = [exact_lipschitz(r, k) for k in ("speed", "steer")]
    start, updates = invariant(a, row_sum, currents)
    require(np.all(recurrent(a, row_sum, start) + currents <= start), "invalid comparison vector")
    scale = policy.input_norm.std.clamp_min(policy.input_norm.std_floor)
    require(policy.input_norm.layout.widths == (144, 144, 4, 2), "wrong code")
    floor = min(F(float(x)) for x in scale[288:292])
    require(floor > 0, "invalid odor normalization")

    def bound(state):
        return {name: [ceiling(q, state[dn, j]) for q in coeff] for j, name in enumerate(COLUMNS)}

    # Fastest possible response when voltages start identical. The increment
    # may vary adversarially on every substep, a superset of 20 Hz inputs.
    fresh = {}
    state = np.zeros_like(start)
    for k in range(1, 401):
        state = propagate(a, row_sum, coeffs[:, :1], coeffs[:, 1:], state, currents)
        if k % 5 == 0:
            fresh[str(k)] = bound(state)
    result = {}
    v = start
    for i in range(max(TICKS) + 1):
        if i in TICKS:
            result[str(i)] = bound(v)
        if i < max(TICKS):
            v = propagate(a, row_sum, coeffs[:, :1], coeffs[:, 1:], v)
    return dict(
        frozen=frozen_fingerprint(policy),
        graph_sha256=GRAPH,
        kernels_sha256=hashlib.sha256(weights.tobytes() + tau.tobytes()).hexdigest(),
        invariant_sha256=hashlib.sha256(start.tobytes()).hexdigest(),
        updates=updates,
        seeds=counts,
        upper_nano=result,
        onset_nano=fresh,
        odor_denominator=[floor.numerator, floor.denominator],
        raw_odor_upper_nano={
            key: {i: [math.ceil(x / floor) for x in raw["odor"]] for i, raw in data.items()}
            for key, data in (("past", result), ("fresh", fresh))
        },
    )


def run(root, endpoints):
    import tempfile

    from flytrack_core.contracts import file_sha256
    from flytrack_v3.circuit import changes, fingerprint
    from flytrack_v3.ppo_recovery import ARMS
    from flytrack_v3.ppo_wave import DYNAMICS, START

    from scripts.v3.circuit_fit import restore_vectors
    from scripts.v3.recovery_eval import CONFLICT, restore
    from scripts.v3.recovery_report import revision
    from scripts.v3.step2_report import model_for

    torch.set_num_threads(1)
    rev = revision(root)
    data = {}
    c = model_for(root)

    def evaluate(name):
        digest = fingerprint(changes(c.policy))
        info = certify(c.policy)
        require(fingerprint(changes(c.policy)) == digest, "changed recurrent dynamics")
        data[name] = dict(dynamics=digest, **info)
        print(name, data[name]["updates"], data[name]["upper_nano"]["3000"], flush=True)

    evaluate("vo2")
    baseline = restore_vectors(c, root / "stage/data/dag4/96")
    require(baseline["dynamics"] == DYNAMICS and baseline["checkpoint"] == START, "wrong D3")
    evaluate("dag4")
    with tempfile.TemporaryDirectory(dir=root / "tmp") as folder:
        f = Path(folder)
        for tag in ("model_card.json", "vectors.pt"):
            record = root / "inputs" / ("conflict-" + tag)
            require(file_sha256(record) == CONFLICT[tag], "different baseline")
            (f / tag).write_bytes(record.read_bytes())
        restore(c, "conflict", f, rev)
    evaluate("conflict")
    if endpoints:
        verification = json.loads((root / "results/training.json").read_text())
        require(verification["revision"] == rev, "wrong batch")
        for arm in ARMS:
            folder = root / "records" / arm / "306"
            card = restore_vectors(c, folder)
            verified = verification["arms"][arm]["cards"]["306"]
            require(
                card["dynamics"] == verified["dynamics"]
                and card["checkpoint"] == verified["checkpoint"],
                "wrong endpoint",
            )
            evaluate(arm)
    return dict(
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        raw_odor_definition=(
            "Four ORN responses in [0,1] before normalization, not concentrations. Same "
            "validity and all other inputs. Fresh starts from identical voltages. Past "
            "assumes encoded inputs identical throughout the suffix."
        ),
        time_index=(
            "Integrated neural substeps. The first differing or common code gives a "
            "command after five substeps, applied over [0,0.05) seconds."
        ),
        model="ideal softplus, exact neural recurrence with stored CPU weights and tau",
        coordinate="maximum absolute seed drive discrepancy, identical later codes",
        unit="ceil(1e9 x upper bound on m/s or rad/s per unit discrepancy)",
        scaling=[GRID, STATE],
        step_seconds=0.01,
        revision=rev,
        results=data,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--endpoints", action="store_true")
    args = parser.parse_args()
    result = run(args.root, args.endpoints)
    with args.out.open("x") as fp:
        json.dump(result, fp, sort_keys=True, indent=2, allow_nan=False)
