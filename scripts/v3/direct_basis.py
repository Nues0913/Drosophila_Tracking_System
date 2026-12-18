"""Recompute the 12 biological search directions on sealed D3 training data."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import PLASTIC, changes, fingerprint, frozen_fingerprint, install

from scripts.v3.recovery_eval import CONFLICT_REVISION, restore
from scripts.v3.step2_report import model_for


def samples(source, world, per=4):
    base = source / f"stage/data/c4{world}"
    meta = json.loads((base / "manifest.json").read_text())
    f = base / "data.pt"
    if (
        meta["collection"] != "observation-dagger-v1"
        or meta["chunk"] != 80
        or meta["demo"] != 0
        or meta["offset"] != 14000
        or meta["sha256"] != file_sha256(f)
    ):
        raise ValueError("expected sealed collection-only D3 inputs")
    m = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
    n = sum(meta["counts"])
    if list(meta["counts"]) != [32, 20, 16, 12] or meta["episodes"] != list(
        range(1210114000, 1210114000 + n)
    ):
        raise ValueError("wrong collection partition")
    ids = torch.arange(m["case"].shape[0])
    ix = ids % n
    case = m["case"][:, 44:60]
    x = m["code"][:, 44:60]
    strong = m["raw_odor"][:, 44:60, :].mean(2) >= 0.2
    odor = x[..., 289] - x[..., 291]
    wind = x[..., 292] - x[..., 293]
    clear = (
        (case == 1)
        & (x[..., 296] > 0.5)
        & (x[..., 297] > 0.5)
        & (odor.abs() > 1e-5)
        & (wind.abs() > 1e-5)
    )
    live = m["live"][:, :60].all(1)
    hidden = m["occluded"][:, 44:60].all(1) & (case != 3).all(1)
    groups = [
        ("normal", (ix < 32) & (case == 0).all(1)),
        ("noise", (ix >= 52) & (ix < 68) & (case == 0).all(1)),
        ("strong", hidden & (((case == 1) & strong).sum(1) >= 10)),
        ("weak", hidden & (((case == 1) & ~strong).sum(1) >= 10)),
    ]
    if world == "wind":
        groups.extend(
            [
                ("against", hidden & ((clear & (wind * odor < 0)).sum(1) >= 8)),
                ("agree", hidden & ((clear & (wind * odor > 0)).sum(1) >= 8)),
                ("lost", hidden & ((case == 2).sum(1) >= 10)),
            ]
        )
    ret = []
    for label, sel in groups:
        valid = ids[sel & live]
        if len(valid) < per:
            raise ValueError(f"insufficient {world} {label} {len(valid)}")
        sign = m["teacher"][valid, 44:60, 1].mean(1)
        chosen = valid[
            torch.argsort(sign, stable=True)[torch.linspace(0, len(valid) - 1, per).round().long()]
        ]
        print("ROWS", world, label, len(valid), chosen.tolist(), flush=True)
        for i in chosen.tolist():
            # The visible columns are drift constraints only.
            ret.append(
                (
                    world + "-" + label,
                    i,
                    m["code"][i, :60].clone(),
                    m["initial"][i].clone(),
                    m["teacher"][i, 44:60].clone(),
                    meta["sha256"],
                )
            )
    return ret


def pilot_rows(r, s):
    torch.set_num_threads(1)
    torch.manual_seed(9218)
    c = model_for(r)
    vo = changes(c.policy)
    meta = restore(c, "conflict", r / "inputs/conflict", CONFLICT_REVISION)
    p = c.policy
    before = frozen_fingerprint(p)
    base = changes(p)
    rows = samples(s, "wind") + samples(s, "puff")
    raw, v, teacher = [torch.stack([row[j] for row in rows]) for j in (2, 3, 4)]
    params = [dict(p.named_parameters())[k].requires_grad_(True) for k in PLASTIC]

    def flat(a):
        return torch.cat([t.detach().flatten() for t in a]).double().numpy()

    J = []
    y = []
    seen = {}
    for i, row in enumerate(rows):
        key = (row[0].split("-")[0], row[1])
        if key not in seen:
            voltage = v[i : i + 1]
            outputs = []
            for z in raw[i : i + 1].unbind(1):
                step = p.forward_code(z, voltage)
                voltage = step.central_state
                outputs.append(step.dist.mode()[0])
            a = torch.stack(outputs)
            grads = []
            for j, measure in enumerate(a[44:60].mean(0)):
                grads.append(flat(torch.autograd.grad(measure, params, retain_graph=j == 0)))
            seen[key] = (grads, a.detach().numpy())
        dy, a = seen[key]
        y.append(a)
        J.extend(dy)
        print("PREFIX_J", i, key, row[0], np.round(a[-16:].mean(0), 4).tolist(), flush=True)
    if (
        fingerprint(changes(p)) != meta["dynamics"]
        or before != frozen_fingerprint(p)
        or not np.isfinite(J).all()
    ):
        raise ValueError("nonfinite sensitivities or modified actor")
    with (r / "records/prefix.npz").open("xb") as f:
        np.savez_compressed(
            f,
            J=np.array(J),
            offset=flat([base[k] - vo[k] for k in PLASTIC]),
            actor=np.stack(y),
            teacher=teacher.numpy(),
            groups=np.asarray([row[0] for row in rows]),
            indices=np.array([row[1] for row in rows]),
            hashes=np.asarray([row[-1] for row in rows]),
            shapes=np.array([a.numel() for a in params]),
            odor=(raw[..., 289] - raw[..., 291]).numpy(),
            wind=(raw[..., 292] - raw[..., 293]).numpy(),
        )
    print("FULL_PREFIX", len(seen), len(y), flush=True)


def radii(p, offset):
    c = p.core
    z = np.zeros_like(offset)
    a, b, d = np.split(z, (len(c.gain_theta), len(c.gain_theta) + len(c.gain_delta)))
    a[:] = 0.44
    a[c.plastic_index.cpu().numpy()] = 0
    q = (c.gain_theta[c.plastic_index] + c.gain_delta).detach().cpu().numpy()
    for side, lim in ((1, c.plastic_hi), (-1, c.plastic_lo)):
        bound = np.log(np.expm1(lim.double().cpu().numpy()))
        if side == 1:
            b[:] = np.minimum(2.5, bound - q)
        else:
            b[:] = np.minimum(b, q - bound)
    b[:] = np.maximum(0.0, b - 0.0005)
    d[:] = 1.25
    if (np.abs(offset[: len(a)]) + a > 0.75).any():
        raise ValueError("gain range exceeds preregistration")
    return z


def emit(base, delta):
    result = {}
    start = 0
    for name in PLASTIC:
        end = start + base[name].numel()
        result[name] = base[name] + torch.as_tensor(delta[start:end], dtype=base[name].dtype)
        start = end
    if start != len(delta):
        raise ValueError("extra parameters")
    return result


LABELS = (
    "common_speed",
    "strong_speed",
    "wind_speed",
    "bias_cancel",
    "conflict",
    "odor",
    "wind",
    "offset",
    "carry",
    "motion",
    "plume",
    "visible",
)


def effects(rows, data):
    groups = data["groups"]
    hidden = np.asarray([not ("noise" in k or "normal" in k) for k in groups])
    wind = np.char.startswith(groups, "wind") & hidden
    strong = np.char.endswith(groups, "strong") & hidden
    against = np.char.endswith(groups, "against")
    lost = np.char.endswith(groups, "lost")
    q = np.stack([row[2].numpy() for row in rows])
    L, R = q[..., 289], q[..., 291]
    d = np.zeros((len(LABELS), len(hidden), 2))
    a = data["actor"]
    current = a[:, -16:].mean(1)
    carry = a[:, 28:44].mean(1)[:, 1]
    teacher = data["teacher"][:, :, 1].mean(1)
    cue = L[:, 44:60].mean(1) - R[:, 44:60].mean(1)
    flow = data["wind"][:, 44:60].mean(1)
    pairs = (L[:, 42:58] * R[:, 44:60] - R[:, 42:58] * L[:, 44:60]).mean(1)

    def centered(x, mask):
        vals = x[mask].astype("float64")
        vals = vals - vals.mean()
        return np.clip(vals / max(np.std(vals), 1e-7), -1.8, 1.8)

    d[0, hidden, 0] = -0.006
    d[1, strong, 0] = -0.004
    d[2, wind, 0] = -0.005
    d[3, :, 1] = 0.025
    d[4, against, 1] = 0.080 * centered(teacher - current[:, 1], against)
    d[5, hidden, 1] = 0.080 * centered(cue, hidden)
    d[6, wind, 1] = 0.080 * centered(flow, wind)
    d[7, lost, 1] = 0.060 * centered(teacher - current[:, 1], lost)
    d[8, hidden, 1] = 0.060 * centered(carry, hidden)
    d[9, hidden, 1] = 0.060 * centered(pairs, hidden)
    d[10, hidden & ~wind, 1] = 0.060 * centered(teacher - current[:, 1], hidden & ~wind)
    d[11, ~hidden, 1] = 0.045 * centered(current[:, 1], ~hidden)
    return d.reshape(len(d), -1), hidden


def directions(data, p, rows):
    J = data["J"]
    r = radii(p, data["offset"])
    targets, hidden = effects(rows, data)
    scales = np.tile([0.005, 0.06], len(hidden))
    scales[np.repeat(~hidden, 2)] *= 0.55
    B = J * r[None] / scales[:, None]
    # Match individual response changes, penalize movement in every context.
    # Smoothly damp small-singular-value directions. Limit trust in one coordinate.
    scale = np.sqrt(0.001 + np.linalg.norm(B, axis=0))
    C = B / scale
    rhs = targets / scales
    mat = C @ C.T

    def bounded(desired):
        # Freeze the variables at the largest excursions and refit the residual.
        q = np.zeros(C.shape[1])
        free = np.ones_like(q, dtype=bool)
        g = mat.copy()
        rest = desired.copy()
        for _ in range(24):
            x = (np.linalg.solve(g + 0.025 * np.eye(len(C)), rest) @ C) / scale
            clip = free & (np.abs(x) > 0.23)
            if not clip.any():
                break
            q[clip] = 0.23 * np.sign(x[clip])
            rest -= B[:, clip] @ q[clip]
            g -= C[:, clip] @ C[:, clip].T
            free[clip] = False
        q[free] = np.clip(x[free], -0.23, 0.23)
        return q

    v = np.array([bounded(d) for d in rhs])
    return v, r, hidden, targets


def measure(r, s):
    torch.set_num_threads(1)
    data = np.load(r / "records/prefix.npz")
    c = model_for(r)
    card = restore(c, "conflict", r / "inputs/conflict", CONFLICT_REVISION)
    p = c.policy
    base = changes(p)
    frozen = frozen_fingerprint(p)
    rows = samples(s, "wind") + samples(s, "puff")
    assert np.array_equal(data["indices"], np.array([row[1] for row in rows]))
    B, radius, mask, targets = directions(data, p, rows)
    raw, initial = [torch.stack([row[j] for row in rows]) for j in (2, 3)]

    def apply(weight):
        install(p, emit(base, weight))
        v = initial
        outs = []
        for x in raw.unbind(1):
            result = p.forward_code(x, v)
            v = result.central_state
            outs.append(result.dist.mode())
        return torch.stack(outs[-16:], 1).mean(1).numpy().astype(float).flatten()

    with torch.no_grad():
        ref = apply(np.zeros_like(radius))
        print(
            "RESET_ERROR", np.max(abs(ref - data["actor"][:, -16:].mean(1).flatten())), flush=True
        )
        assert np.max(abs(ref - data["actor"][:, -16:].mean(1).flatten())) < 1.0e-4
        numeric = []
        for name, b in zip(LABELS, B, strict=True):
            pred = data["J"] @ (radius * b)
            pos = apply(b * radius) - ref
            neg = apply(-b * radius) - ref
            numeric.append([pos, neg])

            def fmt(x):
                q = x.reshape(-1, 2)
                hid = q[mask]
                vis = q[~mask]
                return np.round(
                    [
                        hid[:, 0].mean() * 1000,
                        1000 * hid[:, 0].std(),
                        hid[:, 1].mean(),
                        hid[:, 1].std(),
                        1000 * abs(vis[:, 0]).max(),
                        abs(vis[:, 1]).max(),
                    ],
                    4,
                ).tolist()

            print(
                name,
                "n",
                int((abs(b) > 0.02).sum()),
                "max",
                round(max(abs(b)), 3),
                "P",
                fmt(pred),
                "A",
                fmt(pos),
                "B",
                fmt(neg),
                flush=True,
            )
        install(p, base)
        assert fingerprint(changes(p)) == card["dynamics"] and frozen == frozen_fingerprint(p)
    with (r / "records/bounded.npz").open("xb") as h:
        np.savez_compressed(
            h,
            vectors=B,
            radius=radius,
            observed=np.array(numeric),
            reference=ref,
            predicted=(B * radius) @ data["J"].T,
            labels=np.asarray(LABELS),
            hidden=mask,
            targets=targets,
        )


SCALES = np.array([1.5, 1.0, 1.0, 0.6, 1.25, 0.95, 1.0, 1.2, 1.0, 1.0, 1.0, 0.7])


def package(r, s):
    # Fixed scales agreed before any rollouts. This cannot inspect development data.
    fit = np.load(r / "records/bounded.npz")
    rows = samples(s, "wind") + samples(s, "puff")
    idx = [0, 1, 4, 5, 28, 29, 32, 33, 8, 12, 16, 20, 24, 25, 36, 40]
    codes, initial = [np.stack([rows[i][k].numpy() for i in idx]) for k in (2, 3)]
    visible = np.asarray([any(n in rows[i][0] for n in ("normal", "noise")) for i in idx])
    if not np.array_equal(visible, np.arange(16) < 8):
        raise ValueError("missing visible and hidden examples for audit")
    with (r / "inputs/audit.npz").open("xb") as f:
        np.savez_compressed(f, code=codes, initial=initial, visible=visible)
    if tuple(fit["labels"]) != LABELS or not np.isfinite(fit["vectors"]).all():
        raise ValueError("invalid sensitivity search space")
    with (r / "inputs/basis.npz").open("xb") as f:
        np.savez_compressed(
            f, vectors=fit["vectors"] * SCALES[:, None], radius=fit["radius"], names=fit["labels"]
        )
    for name in ("basis.npz", "audit.npz"):
        print(name, file_sha256(r / "inputs" / name))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("response", "measure", "package"))
    cli.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Prior registration root with stage/data/c4wind and c4puff",
    )
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    {"response": pilot_rows, "measure": measure, "package": package}[args.stage](
        args.root, args.inputs
    )
