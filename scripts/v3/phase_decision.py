"""Fixed-model audit for a further isolated B trial."""

import argparse
from pathlib import Path

import numpy as np
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import read, write_new
from scripts.v3.odor_timing import CELLS
from scripts.v3.phase_common import MODELS, N, arms, numbers
from scripts.v3.phase_gate import causal_gate, duration, measure, memory_gate


def bundle(root, model, block, cell, section):
    path = root / f"{model}-{block}-{cell}-{section}"
    meta = read(path / "result.json")
    info = meta["report"]
    world, motion = CELLS[cell]
    if (
        meta["cell"] != cell
        or meta["smoke"]
        or not meta["unmodified"]
        or meta["tf32"]
        or meta["identity"]["model"] != model
        or meta["block"] != block
        or meta["section"] != section
        or (info["cell"], info["world"], info["motion"]) != (cell, world, motion)
    ):
        raise ValueError("wrong or unqualified run metadata")
    return path, meta, info


def sample(root, model, block, cell):
    path, meta, info = bundle(root, model, block, cell, "probe")
    if (
        info["seeds"] != numbers("probe", cell)
        or file_sha256(path / "probe.npz") != info["archive"]
    ):
        raise ValueError("incorrect probe bytes or episode keys")
    return meta, np.load(path / "probe.npz", allow_pickle=False)


def primary(a):
    hold = a["intact_hold"][:, :, :80, 1]
    return measure(
        hold, a["intact_brief"][:, :, 5:25, 1], a["intact_reverse"][:, :, :20, 1], hold[:, :, :5]
    )


def tracking(root, cell, block):
    path, meta, info = bundle(root, "bp", block, cell, "closed")
    if file_sha256(path / "episodes.json") != info["episodes"]:
        raise ValueError("incorrect episode digest")
    rows = read(path / "episodes.json")
    target = arms("bp", block)
    keys = numbers("closed", cell)
    if (
        len(rows) != 2 * N * len(target)
        or not info["proof"]["paired"]
        or info["proof"]["max_separation_m"] > 0.01
        or info["proof"]["visible_gap_m"] > 0.01
    ):
        raise ValueError("incomplete matched panel")
    results = {}
    for label in target:
        group = [r for r in rows if r["arm"] == label]
        if [r["episode_seed"] for r in group] != keys * 2 or [r["scenario"] for r in group] != [
            "occlusion"
        ] * N + ["normal"] * N:
            raise ValueError("unmatched rows")
        results[label] = np.array([r["window_hits"] for r in group], dtype=float).reshape(2, N)
    return results, info["proof"], meta["identity"]


def analyze(root, final):
    values = {}
    hardware = set()
    parameters = {}
    stimuli = {}
    versions = set()
    for model in MODELS:
        cells = []
        for i in range(4):
            meta, a = sample(root, model, "baseline", i)
            with a:
                values_i = primary(a)
                if not np.array_equal(a["intact_null"][:, 0], a["intact_null"][:, 1]):
                    raise ValueError("broken null")
                cells.append(values_i)
            info = meta["identity"]
            hardware.add((info["device"], info["torch"], info["manifest"]))
            versions.add(meta["revision"])
            if (
                parameters.setdefault(model, info) != info
                or stimuli.setdefault(i, meta["report"]["stimulus"]) != meta["report"]["stimulus"]
            ):
                raise ValueError("inconsistent stimulus or weights")
        values[model] = {k: np.stack([v[k] for v in cells]) for k in cells[0]}
    if len(hardware) != 1 or len(versions) != 1:
        raise ValueError("mixed hardware, version or inputs")
    comparison = memory_gate(values["ap"], values["bp"])
    result = dict(
        comparison=comparison,
        identity=parameters,
        revision=versions.pop(),
        cells=list(CELLS),
        levels={
            m: {
                k: dict(
                    mean=float(x.mean()),
                    by_cell=x.mean(1).tolist(),
                    by_world=x.reshape(2, -1).mean(1).tolist(),
                )
                for k, x in metrics.items()
            }
            for m, metrics in values.items()
        },
    )
    if not final:
        return result

    silence = arms("bp", "silence")
    times = []
    quality = []
    for i in range(4):
        meta, a = sample(root, "bp", "baseline", i)
        alt, b = sample(root, "bp", "silence", i)
        if (
            alt["identity"] != parameters["bp"]
            or alt["revision"] != result["revision"]
            or alt["report"]["stimulus"] != stimuli[i]
        ):
            raise ValueError("wrong lesion input")
        with a, b:
            for key, length in (
                ("history", 20),
                ("hold", 80),
                ("hold_dn", 80),
                ("central_rms", 80),
            ):
                intact = a["intact_" + key]
                restored = b["silence_restore_" + key]
                x = intact[:, :length] if key == "central_rms" else intact[:, :, :length]
                if not np.array_equal(x, restored):
                    raise ValueError("unrestored " + key)
            times_i = []
            for op in silence[:-1]:
                if not np.array_equal(a["intact_history"], b[op + "_history"]):
                    raise ValueError("pre-cue mismatch")
                raw = b[op + "_hold"][:, :, :, 1]
                signed = (raw[:, 0] - raw[:, 1]) * 0.5
                times_i.append(duration(signed, signed[:, :5].max(1)))
            times.append(times_i)
        before, p1, id1 = tracking(root, i, "baseline")
        after, p2, id2 = tracking(root, i, "silence")
        if (
            id1 != id2
            or id1 != parameters["bp"]
            or p1["reference"] != p2["reference"]
            or p1["snapshot"] != p2["snapshot"]
        ):
            raise ValueError("invalid causal controls")
        if not np.array_equal(before["intact"], after["silence_restore"]):
            raise ValueError("tracking not restored")
        quality.append([after[label] for label in silence[:-1]])
    estimate = causal_gate(
        np.stack(times, axis=1), np.stack(quality, axis=1), comparison["b3"]["mean"]
    )
    result.update(
        silence=estimate,
        restored=True,
        cross_type="NOT RUN: only one admissible distinct edge control",
        scope="single seed; reduced criterion; no topology or deployment decision",
        consider_b_guidance=bool(comparison["eligible"] and estimate["eligible"]),
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--final", action="store_true")
    args = cli.parse_args()
    print(write_new(args.out, analyze(args.root, args.final)))
