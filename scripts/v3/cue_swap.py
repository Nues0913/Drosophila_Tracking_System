"""Offline reflection of one input modality at a time in saved VO2 windows."""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import fingerprint, load_circuit
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.deterministic import MatchedInference

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_io import read, write_new
from scripts.v3.cue_report import FIELDS, event_row, validate_rows, verified
from scripts.v3.cue_study import ARMS, CELLS, DELAYS, EPS, alter, events, probe, window
from scripts.v3.odor_report import write_table

# Keep the batch size and first five lanes of the original seven-arm run.
LANES = ARMS[:5] + ("odor_swap", "wind_swap")


def reflect(obs, n):
    frame = alter(obs, n)
    frame["odor"][5 * n : 6 * n] = obs["odor"][:n].flip(1)
    frame["odor"][6 * n :] = obs["odor"][:n]
    frame["wind"][6 * n :] = obs["wind"][:n].flip(1)
    return frame


def check_mirror(receptors):
    """Check all channels after the encoder, including the untouched modality."""
    ref = receptors[:, 0]
    np.testing.assert_array_equal(receptors[:, 5], ref[:, [2, 3, 0, 1, 4, 5]])
    np.testing.assert_array_equal(receptors[:, 6], ref[:, [0, 1, 2, 3, 5, 4]])


def decompose(intact, swapped, averaged):
    return dict(
        effect=intact - averaged,
        odd=(intact - swapped) / 2,
        rest=(intact + swapped) / 2 - averaged,
    )


def rows(points, records, traj, command, sensors):
    # Event labels and bearing are joined only after the model has finished.
    for j, point in enumerate(points):
        event = event_row(point, records[point["row"]], traj)
        fields = {k: event[k] for k in (*FIELDS, "kind", "tick", "odor_side", "wind_side")}
        side = np.sign(event["bearing"])
        for delay in DELAYS:
            if delay > point["n"]:
                continue
            cmd = command[j, delay - 1].astype(float)
            orn = sensors[j, delay - 1, :, :4].astype(float).reshape(len(LANES), 2, 2).mean(1)
            for name in ("odor", "wind"):
                avg, mirror = (LANES.index(name + "_" + label) for label in ("mean", "swap"))
                result = dict(
                    **fields,
                    delay=delay,
                    modality=name,
                    full_shift=orn[0, 0] - orn[avg, 0],
                    partial_shift=orn[0, 1] - orn[avg, 1],
                )
                for part, value in decompose(cmd[0], cmd[mirror], cmd[avg]).items():
                    result["speed_" + part] = value[0]
                    result["toward_" + part] = side * value[1]
                yield result


def part(p, traj, points, original, start, records, puff):
    group = points[start : start + 24]
    ids, _, safe, valid = window(group)
    index = slice(start, start + len(group))

    def tensor(name):
        return torch.as_tensor(original[name][index], device=p.log_std.device)

    result, errors, receptors = probe(
        p,
        traj,
        ids,
        safe,
        valid,
        tensor("start"),
        tensor("k"),
        tensor("code").transpose(0, 1).contiguous(),
        reflect,
    )
    sensed = receptors.transpose(0, 1).cpu().numpy()
    live = valid.T
    check_mirror(sensed[live])
    for name in ("command", "rates"):
        now = result[name][live]
        before = original[name][index][live]
        errors[name] = float(np.abs(now[:, :5] - before[:, :5]).max())
        if puff:
            np.testing.assert_array_equal(now[:, 0], now[:, 6])
    if not all(v <= EPS for v in errors.values()):
        raise ValueError(f"unmatched original controls {errors}")
    return list(rows(group, records, traj, result["command"], sensed)), errors


def measure(folder, p, seed, cell, source):
    meta = read(folder / "manifest.json")
    validate_rows(meta, seed, cell, source)
    if meta["device"] != p.log_std.device.type or meta["torch"] != str(torch.__version__):
        raise ValueError("exact mirror checks require the recording backend and torch build")
    if not p.encoder.shared_adaptation or fingerprint(p.state_dict()) != meta["weights"]:
        raise ValueError("expected frozen original and shared olfactory adaptation")
    traj = verified(folder, "trajectory", meta)
    original = verified(folder, "replay", meta)
    points = events(traj)
    if points != meta["events"] or len(points) != len(original["code"]):
        raise ValueError("event alignment")
    out = []
    errors = {}
    for start in range(0, len(points), 24):
        group, stats = part(
            p, traj, points, original, start, meta["rows"], CELLS[cell][0] == "v1compat"
        )
        out.extend(group)
        for k, v in stats.items():
            errors[k] = max(errors.get(k, 0.0), v)
    if fingerprint(p.state_dict()) != meta["weights"]:
        raise ValueError("policy changed")
    return out, dict(
        errors=errors,
        events=len(points),
        rows=len(out),
        manifest=file_sha256(folder / "manifest.json"),
    )


@torch.no_grad()
def run(args):
    with MatchedInference() if args.device == "cuda" else ScipyInference():
        return measure_cohort(args)


def measure_cohort(args):
    checks = {}
    out = []
    for seed in range(1, 6):
        p = load_circuit(args.models, REGISTRY, "VO2", seed, args.device).policy
        p.refresh_rest_state(full=True)
        for cell in range(len(CELLS)):
            folder = args.root / f"seed{seed}-{cell}"
            batch, stats = measure(folder, p, seed, cell, args.source)
            checks[folder.name] = stats
            out.extend(batch)
            print("CHECKED", folder.name, len(batch), max(stats["errors"].values()), flush=True)
    digest = write_table(args.out / "swaps.csv", out)
    report = dict(
        checks=checks,
        source=args.source,
        revision=args.revision,
        device=args.device,
        lanes=LANES,
        rows=len(out),
        sha256=digest,
    )
    print("COMPLETE", len(out), write_new(args.out / "verified.json", report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if len(args.revision) != 40 or set(args.revision) - set("0123456789abcdef"):
        raise ValueError("expected git SHA")
    torch.set_num_threads(1)
    run(args)
