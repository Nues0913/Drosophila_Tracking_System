"""Localize the central contribution to a left/right history effect.

No gradients, actor changes, target labels or training rewards. All post-cue
inputs, including the receptor response, are equal within each pair.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint
from flytrack_v3.lesions import (
    NoMatch,
    Perturbation,
    absolute_weights,
    cells,
    feedback_sets,
    matched_cells,
)

from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import CANDIDATES, load_a3, source
from scripts.v3.temporal_probe import REPS, SEED, interval

SEEDS = (3901, 3902, 3903)
MARKS = (0, 1, 5, 10, 20, 40, 80)
TOLERANCE = 2e-5


def mirror(x, mode):
    require(mode in ("odor", "wind", "both") and x.shape[-1] == 298, "unexpected sensory layout")
    y = x.clone()
    if mode in ("both", "odor"):
        y[..., 288:292] = x[..., [290, 291, 288, 289]]
    if mode in ("both", "wind"):
        y[..., 292:294] = x[..., [293, 292]]
    return y


def erase(state, ids):
    a, b = state.chunk(2, 0)
    require(a.shape == b.shape, "missing counterpart")
    out = state.clone()
    left, right = out.chunk(2, 0)
    left[:, ids] = right[:, ids] = (a[:, ids] + b[:, ids]) / 2
    return out


def plans(p):
    g = p.graph
    motor = p.readout.node_indices.numpy()
    absolute = absolute_weights(p)
    result = {}
    for name in CANDIDATES:
        target = cells(g, name)
        require(not np.isin(target, motor).any(), "direct readout interference")
        result["state/" + name] = target
        unique = set()
        for s in SEEDS:
            try:
                ids = matched_cells(g, target, s, motor)
            except NoMatch:
                continue
            require(not np.isin(ids, motor).any(), "matched to motor node")
            if tuple(ids) not in unique:
                result[f"matched_state/{name}/{s}"] = ids
                unique.add(tuple(ids))
    for name in ("EPG", "PFNa"):
        try:
            sets = feedback_sets(g, name, SEEDS, absolute=absolute)
        except NoMatch:
            continue
        for k, option in sets.items():
            result[k] = Perturbation.create(p, **option)
    return result


def intervention_metadata(p, intervention):
    if isinstance(intervention, np.ndarray):
        return dict(
            kind="state",
            cells=intervention.tolist(),
            bodies=p.graph.node_ids[intervention].tolist(),
        )
    return intervention.description


def fixtures(p, clean, replay):
    meta = read(replay / "source.json")
    require(
        meta["dynamics"] == fingerprint(changes(p)) and meta["frozen"] == frozen_fingerprint(p),
        "incorrect replay identity",
    )
    seq, expected, seeds = [], [], []
    for k in ("c4wind", "c4puff"):
        manifest, record = source(clean, k)
        require(
            record["live"][:280].all() and record["occluded"][160:280].all(), "truncated stimulus"
        )
        path = replay / (k + ".npz")
        require(file_sha256(path) == meta["files"][k], "unverified CPU reference")
        with np.load(path, allow_pickle=False) as z:
            require(z["seed"].tolist() == manifest["episodes"][32:52], "episode substitution")
            expected.append(np.concatenate((z["action"], z["dn"]), 2)[39:120])
            seeds.extend(z["seed"].tolist())
        seq.append(record["code"][:280].clone())
    return torch.cat(seq, 1), np.concatenate(expected, 1), seeds


def cue(p, code):
    p.refresh_rest_state(full=True)
    n = code.shape[1]
    state = p.initial_central_state(n, "cpu")
    for x in code[:160]:
        state = p.forward_code(x, state).central_state

    def onward(stream):
        v = state
        for x in stream:
            v = p.forward_code(x, v).central_state
        return v

    original = onward(code[160:200])
    starts = {
        mode: torch.cat((original, onward(mirror(code[160:200], mode))))
        for mode in ("both", "wind", "odor")
    }
    return starts, code[200:280].repeat(1, 2, 1)


def read_dn(p, x):
    dn = p.core.rates(x).index_select(1, p.readout.node_indices)
    return p._distribution(p.readout(dn)).mode(), dn


def response(p, start, x, sham, intervention, details=False):
    v = erase(start, intervention) if isinstance(intervention, np.ndarray) else start
    initial, dn = read_dn(p, v)
    values = [torch.cat((initial, dn), 1)]
    state = [v] if details else []
    for i, code in enumerate(x):
        op = intervention if isinstance(intervention, Perturbation) and i < 20 else sham
        y, v, d = op.advance(p, code, v)
        values.append(torch.cat((y, d), 1))
        if details and i + 1 in MARKS:
            state.append(v)
    series = torch.stack(values)
    require(series.isfinite().all(), "nonfinite paired response")
    if details:
        v = torch.stack(state)
        require(v.isfinite().all(), "nonfinite voltage contrast")
        a, b = v.chunk(2, 1)
        voltage = a - b
        signal = p.core.rates(a) - p.core.rates(b)
        # Each row summarizes a paired contrast, not the absolute resting rate.
        result = {}
        for name in CANDIDATES:
            ids = cells(p.graph, name)
            for k, t in (("voltage", voltage), ("rates", signal)):
                result[k + "_" + name] = t[:, :, ids].square().mean(2).sqrt().numpy()
        result["cell_rms"] = signal.square().unflatten(1, (2, 20)).mean(2).sqrt().numpy()
        return series.numpy(), result
    return series.numpy(), {}


def verify(row, expected):
    err = float(abs(row - expected).max())
    require(err <= TOLERANCE, f"reference failed {err:g}")
    return err


def contrast(y):
    a, b = np.split(y, 2, axis=1)
    return np.abs(a[..., 1].astype(float) - b[..., 1])


def quantify(data, ids):
    base = contrast(data["sham"])[:, ids]
    trial = {}
    measures = {}
    for name, y in data.items():
        z = contrast(y)[:, ids]
        trial[name] = z[5:21].mean(0)
        measures[name] = dict(
            mean=float(trial[name].mean()),
            late=float(z[21:].mean()),
            marks=[float(z[i].mean()) for i in MARKS],
            mean_change=float(abs(z[5:21] - base[5:21]).mean()),
        )
    rng = np.random.default_rng(SEED)
    for name, x in trial.items():
        if name.split("/")[0] not in ("state", "feedback"):
            continue
        matched = [v for other, v in trial.items() if other.startswith("matched_" + name + "/")]
        m = measures[name]
        m.update(controls=len(matched), selected=False)
        if not matched:
            continue
        normal = trial["sham"].mean()
        diff = np.mean(matched, axis=0) - x
        draws = diff[rng.integers(len(diff), size=(REPS, len(diff)))].mean(1)
        reduction = 1 - x.mean() / normal if normal > 1e-12 else None
        ci = interval(draws)
        m.update(
            reduction=float(reduction) if reduction is not None else None,
            matched_minus_treated=float(diff.mean()),
            interval=ci,
            selected=bool(
                len(matched) == 3
                and normal >= 0.02
                and reduction >= 0.2
                and all(y.mean() > x.mean() for y in matched)
                and ci[0] > 0
            ),
        )
    return measures


@torch.no_grad()
def run(wave, clean, replay, out):
    torch.set_num_threads(1)
    p = load_a3(wave)
    frozen = frozen_fingerprint(p)
    dynamics = fingerprint(changes(p))
    work = plans(p)
    sham = Perturbation.create(p)
    code, expected, seeds = fixtures(p, clean, replay)
    starts, x = cue(p, code)
    require(torch.equal(x[:, :40], x[:, 40:]), "asymmetric post-cue observations")
    out.mkdir(parents=True, exist_ok=False)
    raw = {}
    errors = {}
    info = {k: intervention_metadata(p, v) for k, v in work.items()}
    write_new(out / "plans.json", info)
    raw["sham"], state = response(p, starts["both"], x, sham, sham, True)
    errors["replay"] = verify(raw["sham"][:, :40], expected)
    raw["equal"], _ = response(p, starts["both"], x, sham, np.arange(p.graph.n_nodes))
    errors["equal"] = verify(raw["equal"][:, :40], raw["equal"][:, 40:])
    for name in ("odor", "wind"):
        raw[name], _ = response(p, starts[name], x, sham, sham)
        errors[name] = verify(raw[name][:, :40], expected)
    print("controls", errors, flush=True)
    for name, condition in work.items():
        raw[name], _ = response(p, starts["both"], x, sham, condition)
        print("processed", name, flush=True)
    restored, _ = response(p, starts["both"], x, sham, Perturbation.create(p))
    errors["restore"] = verify(restored, raw["sham"])
    require(
        frozen == frozen_fingerprint(p) and dynamics == fingerprint(changes(p)), "parameter change"
    )
    # Use simple numeric array names to avoid path-like entries in the NPZ.
    mapping = {k: f"arm_{i:02d}" for i, k in enumerate(raw)}
    arrays = {mapping[k]: v for k, v in raw.items()}
    archive = write_file(out / "responses.npz", lambda f: np.savez_compressed(f, **arrays, **state))
    result = dict(
        seed=seeds,
        marks=MARKS,
        parameters=dict(frozen=frozen, dynamics=dynamics),
        responses=archive,
        assignments=file_sha256(out / "plans.json"),
        mapping=mapping,
        errors=errors,
        worlds={},
    )
    for world, ids in [("wind", slice(0, 20)), ("puff", slice(20, 40))]:
        states = {k: v[:, ids].mean(1).tolist() for k, v in state.items() if k != "cell_rms"}
        result["worlds"][world] = dict(actions=quantify(raw, ids), states=states)
    write_new(out / "summary.json", result)
    print("restore", errors["restore"], archive, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wave", "clean", "replay", "out"):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    run(opts.wave, opts.clean, opts.replay, opts.out)
