"""Same terminal sensors, previous 39 frames intact or reversed. Native CPU readout."""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint

from scripts.v3.circuit_io import write_file, write_new
from scripts.v3.odor_timing import START, STOP
from scripts.v3.step2_report import require
from scripts.v3.temporal_data import load_a3
from scripts.v3.temporal_memory import verify
from scripts.v3.temporal_probe import REPS, SEED, interval
from scripts.v3.temporal_rollout import OFFSETS, WORLDS, N
from scripts.v3.temporal_transfer import load_packet

SIZE = 40


def counterfactual(x, live):
    require(x.ndim == 3 and x.shape[0] == SIZE and x.shape[2] == 298, "wrong sensor window")
    require(
        torch.all(x[:, live, 296:] == x[-1:, live, 296:]), "cannot reverse across missing channels"
    )
    other = x.clone()
    other[:-1, :, 288:294] = x[:-1, :, 288:294].flip(0)
    return other


def integrate(p, x, v):
    for frame in x:
        step = p.forward_code(frame, v)
        v = step.central_state
    measured = torch.cat((step.dist.mode(), step.aux["dn_rates"]), 1)
    return v, measured


def measure(p, frames, live):
    """Counterfactual branches cannot alter the state of the next natural window."""
    p.refresh_rest_state(full=True)
    v = p.initial_central_state(N, "cpu")
    v, _ = integrate(p, frames[:START], v)
    original, reverse = [], []
    for i in range(START, STOP, SIZE):
        x = frames[i : i + SIZE]
        altered = counterfactual(x, live[i : i + SIZE].all(0))
        require(torch.equal(x[-1], altered[-1]), "changed current input")
        _, b = integrate(p, altered, v)
        v, a = integrate(p, x, v)
        original.append(a)
        reverse.append(b)
    return torch.stack(original).numpy(), torch.stack(reverse).numpy()


def table(z):
    signed = z["movement"]
    a, b = z["original"], z["reverse"]
    live = z["live"]
    require(
        live.shape == ((STOP - START) // SIZE, 2 * N) and live.any(0).all(), "missing first window"
    )
    result = dict(windows=int(live.sum()), episodes=int(live.any(0).sum()))
    rng = np.random.default_rng(SEED)
    plan = np.column_stack([rng.integers(N, size=(REPS, N)), N + rng.integers(N, size=(REPS, N))])
    delta = abs(a[..., :2] - b[..., :2])
    result["absolute_change"] = (
        ((delta * live[..., None]).sum(0) / live.sum(0)[:, None]).mean(0).tolist()
    )
    for name, value in {
        "gap": -signed[..., 2],
        "outward": signed[..., 3],
        "side": signed[..., 1],
    }.items():
        turn = name == "side"
        valid = live & (abs(value) > (np.pi / 4 if turn else 0.03))
        response = np.stack((a[..., int(turn)], b[..., int(turn)]), -1)
        if turn:
            response = 0.5 + 0.5 * np.sign(value[..., None] * response)
        by_side = []
        pulls = []
        sizes = []
        for sign in (-1, 1):
            mask = valid & (value * sign > 0)
            count = mask.sum(0)
            support = count > 0
            sizes.append(dict(steps=int(mask.sum()), episodes=int(support.sum())))
            per = (response * mask[..., None]).sum(0) / np.maximum(count[:, None], 1)
            if not support.any():
                continue
            by_side.append(per[support].mean(0))
            den = support[plan].sum(1)
            total = per[plan].sum(1)
            pulls.append(
                np.divide(
                    total, den[:, None], where=den[:, None] > 0, out=np.full_like(total, np.nan)
                )
            )
        row = result[name] = dict(support=sizes)
        if len(pulls) < 2:
            continue
        metric = (by_side[1] + by_side[0]) * 0.5 if turn else by_side[1] - by_side[0]
        bootstrap = (pulls[1] + pulls[0]) * 0.5 if turn else pulls[1] - pulls[0]
        changes = bootstrap[:, 0] - bootstrap[:, 1]
        ok = np.isfinite(changes)
        require(ok.any(), "no two-sided resamples")
        row.update(
            original=float(metric[0]),
            reverse=float(metric[1]),
            difference=float(metric[0] - metric[1]),
            ci=interval(changes[ok]),
            reps=int(ok.sum()),
        )
    return result


@torch.no_grad()
def run(wave, source, world, out):
    torch.set_num_threads(1)
    p = load_a3(wave)
    fixed = frozen_fingerprint(p)
    dyn = fingerprint(changes(p))
    data = []
    check = {}
    for motion in OFFSETS["collect"]:
        d, note, _ = load_packet(source, world, "collect", motion, p)
        with np.load(source / world / "collect" / (motion + ".npz"), allow_pickle=False) as z:
            x = torch.from_numpy(z["code"])
        require(np.array_equal(x.numpy()[..., 288:], d["sensor"][:STOP]), "changed sensory stream")
        a, b = measure(p, x, torch.from_numpy(d["live"]))
        tick = np.arange(START + SIZE - 1, STOP, SIZE)
        valid = d["live"][tick]
        ref = np.concatenate((d["action"][tick], d["dn"][tick]), -1)
        error = verify(a[valid], ref[valid])
        check[motion] = dict(error=error, source=note["digest"])
        require(np.isfinite(b[valid]).all(), "invalid counterfactual")
        data.append(
            dict(
                original=a.astype(float),
                reverse=b.astype(float),
                live=valid,
                seed=d["seed"][None, :],
                movement=d["kinematics"][tick].astype(float),
            )
        )
        print(world, motion, error, int(valid.sum()), flush=True)
    require(frozen_fingerprint(p) == fixed and fingerprint(changes(p)) == dyn, "changed actor")
    arrays = {k: np.concatenate([x[k] for x in data], 1) for k in data[0]}
    require(len(np.unique(arrays["seed"])) == 2 * N, "duplicate episodes")
    stats = table(arrays)
    out.mkdir(exist_ok=False, parents=True)
    digest = write_file(out / "order.npz", lambda f: np.savez_compressed(f, **arrays))
    write_new(
        out / "summary.json",
        dict(world=world, frozen=fixed, dynamics=dyn, files=check, results=stats, digest=digest),
    )
    print("complete", stats["absolute_change"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("world", choices=WORLDS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.wave, args.source, args.world, args.out)
