"""Rebuild Step 1 tables from released records without simulation or learning."""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256

from scripts.v3.circuit_io import read, write_new
from scripts.v3.odor_timing import START, STOP
from scripts.v3.phase_common import MODELS, N, arms, checked_files
from scripts.v3.phase_decision import analyze, bundle, sample
from scripts.v3.phase_gate import duration
from scripts.v3.phase_pairs import comparisons, matrix, trace
from scripts.v3.phase_response import identical_speed, pathways, propagation


def check_gate(a, b):
    """The CPU and GPU summaries must agree, up to roundoff in float64 aggregation."""
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            raise ValueError("decision fields")
        for key in a:
            check_gate(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        if not isinstance(b, list | tuple) or len(a) != len(b):
            raise ValueError("decision size")
        for x, y in zip(a, b, strict=True):
            check_gate(x, y)
    elif isinstance(a, float):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    elif a != b or type(a) is not type(b):
        raise ValueError("inconsistent decision")


def acute(root):
    data = {}
    for i in range(4):
        _, z = sample(root, "bp", "silence", i)
        with z:
            for arm in arms("bp", "silence"):
                x = z[arm + "_hold"][:, :, :, 1]
                signed = (x[:, 0] - x[:, 1]) * 0.5
                d = duration(signed, signed[:, :5].max(1))
                data.setdefault(arm, []).append(d)
    return {
        k: dict(
            seconds=float(np.mean(v)),
            by_world=np.array(v).reshape(2, -1).mean(1).tolist(),
            by_cell=np.mean(v, 1).tolist(),
        )
        for k, v in data.items()
    }


def qa(root, verdict):
    info = read(root / "qualification/verified.json")
    saved = read(root / "audit-complete/verified.json")
    if (
        info != saved
        or info["version"][2:4] != [False, False]
        or len({x["device"] for x in verdict["identity"].values()}) != 1
    ):
        raise ValueError("GPU or precision changed")
    for family in "AB":
        part = info["preflight"][family]
        if (
            len(set(part["passed"])) != 9
            or part["skipped"] != 0
            or file_sha256(root / f"qualification/cuda-{family}.xml") != part["sha256"]
        ):
            raise ValueError("qualification failed")
    result = []
    for m in MODELS:
        base = verdict["identity"][m]
        if base["device"] != info["gpu"]["name"] or base["torch"] != info["version"][0]:
            raise ValueError("incorrect GPU family or environment")
        for i in range(4):
            for block in ("baseline", "silence") if m == "bp" else ("baseline",):
                _, _, r = bundle(root, m, block, i, "closed")
                result.append(r["proof"])
    return dict(
        qualification=info,
        panels=len(result),
        maxima={
            k: max(x[k] for x in result)
            for k in ("max_separation_m", "visible_gap_m", "decode_error")
        },
    )


def instrumental(root):
    """Count saturation and acceleration separately inside the intervention window."""
    levels = {}
    for m in MODELS:
        metrics = []
        for i in range(4):
            _, t = trace(root, m, i, full=True)
            ok = t["active"][:, START:STOP]
            if ok.shape != (2 * N, 600):
                raise ValueError("incorrect validity panel")
            v = t["command"][:, START:STOP]
            u = t["applied"][:, START:STOP]
            mask = np.abs(v - u) > 1e-6
            sat = np.stack(
                ((v[:, :, 0] <= 0.025) | (v[:, :, 0] >= 0.475), np.abs(v[:, :, 1]) >= 1.425), axis=2
            )
            metrics.append(
                dict(
                    active=ok,
                    speed=v[:, :, 0],
                    applied=u[:, :, 0],
                    speed_saturated=sat[:, :, 0],
                    turn_saturated=sat[:, :, 1],
                    speed_limited=mask[:, :, 0],
                    turn_limited=mask[:, :, 1],
                    limited=mask.any(2),
                    mean_abs_turn=np.abs(u[:, :, 1]),
                )
            )
        stats = {}
        for name, indices in (("all", range(4)), ("wind", (0, 1)), ("v1compat", (2, 3))):
            stats[name] = {}
            for case, key in (("occlusion", slice(N)), ("normal", slice(N, 2 * N))):
                block = {
                    k: np.concatenate([metrics[j][k][key] for j in indices]) for k in metrics[0]
                }
                valid = block.pop("active")
                summary = {k: float(x[valid].mean(dtype=float)) for k, x in block.items()}
                counts = {k: int(x[valid].sum()) for k, x in block.items() if x.dtype == bool}
                stats[name][case] = dict(bins=int(valid.sum()), values=summary, counts=counts)
        levels[m] = stats
    return levels


def masks(sealed, root):
    """Resolve the declared neuron IDs independently and account for every removed synapse."""
    match = read(sealed / "matched.json")
    actual = None
    with np.load(sealed / "B/VO2/seed_1/stage2/final/graph.npz", allow_pickle=False) as z:
        ids, links, number = (z[k] for k in ("node_ids", "pre", "synapse_count"))
        if len(ids) != 8894:
            raise ValueError("wrong B population")
        records = [match, *match["cell_controls"]]
        bodies = [set(v["bodies"]) for v in records]
        if (
            [q["seed"] for q in records[1:]] != [3901, 3902, 3903]
            or any(len(x) != 102 for x in bodies)
            or len(set(map(frozenset, bodies))) != 4
            or any(bodies[0] & x for x in bodies[1:])
        ):
            raise ValueError("invalid cell controls")
        for i in range(4):
            _, _, r = bundle(root, "bp", "silence", i, "closed")
            current = r["masks"]
            if (
                current[0] != {"kind": "sham"}
                or len(current) != 5
                or (actual is not None and current != actual)
            ):
                raise ValueError("inconsistent masks")
            actual = current
        details = {}
        for name, reg, mask in zip(arms("bp", "silence")[:-1], records, actual[1:], strict=True):
            targets = np.asarray(reg["nodes"])
            outgoing = np.flatnonzero(np.isin(links, targets))
            if (
                mask["kind"] != "silence"
                or mask["non_dn"] != 102
                or mask["motor_cells"] != 0
                or len(mask["cells"]) != 102
                or set(mask["cells"]) != set(reg["bodies"])
                or not np.array_equal(ids[targets], reg["bodies"])
                or not np.array_equal(outgoing, mask["slots"])
                or mask["edges"] != len(outgoing)
                or mask["synapses"] != int(number[outgoing].sum())
            ):
                raise ValueError("silence does not match the original graph")
            details[name] = {
                k: mask[k]
                for k in ("non_dn", "edges", "synapses", "removed_magnitude", "slots_sha256")
            }
    return dict(interventions=details, overlap=[[len(x & y) for x in bodies] for y in bodies])


def reproduce(root, sealed):
    checked_files(sealed)
    weights = torch.load(
        sealed / "A/VO2/seed_1/stage2/final/weights.pt", map_location="cpu", weights_only=True
    )
    audit = root / "audit-complete"
    if read(audit / "status.json")["status"] != "complete":
        raise ValueError("partial data")
    initial = analyze(root, False)
    check_gate(initial, read(audit / "gate.json"))
    decision = analyze(root, True)
    check_gate(decision, read(audit / "complete.json"))
    integrity = qa(root, decision)
    integrity["masks"] = masks(sealed, root)
    outcomes = matrix(root, decision)
    timing = propagation(root)
    ids = timing["ap"]["anatomy"]["bodies"]["DN"]
    if (
        ids != timing["a3"]["anatomy"]["bodies"]["DN"]
        or decision["identity"]["ap"]["parameters"]["frozen"]
        != decision["identity"]["a3"]["parameters"]["frozen"]
    ):
        raise ValueError("not the same paired readout")
    episodes, causes = comparisons(root, weights, ids)
    return dict(
        gate=decision,
        qa=integrity,
        transmission=timing,
        topology=pathways(sealed, timing),
        matched_inputs=identical_speed(root, weights, ids),
        outcomes=outcomes,
        saturation=instrumental(root),
        silence=acute(root),
        decomposition=causes,
        paired=episodes,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("sealed", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError("choose a new output path")
    results = reproduce(args.records, args.sealed)
    for key, x in results.items():
        print(key, write_new(args.output / (key + ".json"), x), flush=True)
    print("verified", results["outcomes"]["rows"], "episodes", len(results["paired"]), "pairs")


if __name__ == "__main__":
    main()
