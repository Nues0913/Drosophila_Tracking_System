"""Counterfactual replay of recorded observations from each circuit's own rest.

Only observation codes and membrane voltages enter forward_code. All rows
are observational training histories. The summaries cannot estimate the
success rate of an actor that would have taken different actions.
"""

import argparse
import time
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import (
    PLASTIC,
    PRIMARY,
    changes,
    fingerprint,
    frozen_fingerprint,
    install,
    load_circuit,
)

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_data import training_set
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV, settings


@torch.no_grad()
def reference(p, data, *, diagnostics=False):
    """Rebuild trajectories without advancing past a previous episode boundary.

    The first axis of returned tensors follows the input's row order. Only
    live steps are meaningful. These outputs are training targets, never inputs.
    """
    p.refresh_rest_state(full=True)
    n = int(data["row"].max()) + 1
    full = p.initial_central_state(n, p.log_std.device)
    active = torch.ones(n, dtype=torch.bool, device=full.device)
    length = data["code"].shape[1]
    result = {"mean": full.new_empty((len(data["row"]), length, 2))}
    if diagnostics:
        result["dn"] = full.new_empty((len(data["row"]), length, 10))
    peak = []
    for b in range(int(data["block"].max()) + 1):
        ids = (data["block"] == b).nonzero().flatten()
        rows = data["row"][ids]
        if (
            not len(ids)
            or len(rows.unique()) != len(rows)
            or not active[rows].all()
            or not data["live"][ids, 0].all()
        ):
            raise ValueError("invalid reference trajectory")
        state = full[rows]
        means, rates = [], []
        for signal in data["code"][ids].unbind(1):
            step = p.forward_code(signal, state)
            state = step.central_state
            means.append(step.dist.mean)
            if diagnostics:
                rates.append(step.aux["dn_rates"])
            peak.append(state.abs().amax())
        result["mean"][ids] = torch.stack(means, 1)
        if diagnostics:
            result["dn"][ids] = torch.stack(rates, 1)
        full[rows] = state
        active.fill_(False)
        active[rows] = data["live"][ids, -1]
    maximum = torch.stack(peak).amax()
    if not maximum.isfinite() or any(not x.isfinite().all() for x in result.values()):
        raise ValueError("nonfinite reference replay")
    return result, float(maximum)


def strata(data):
    worlds = settings()[0]["worlds"]
    live = data["live"]
    for i, world in enumerate(worlds):
        keep = live & (data["world"][:, None] == i)
        visible = keep & ~data["occluded"]
        for name, mask in (
            ("visible", visible),
            ("occluded", keep & data["occluded"]),
            ("present", keep & (data["case"] == 1)),
            ("lost", keep & (data["case"] == 2)),
            ("avoid_wall", keep & (data["case"] == 3)),
        ):
            if mask.any():
                yield world + "/" + name, mask


def report(p, ref, pred, data):
    d = p.readout

    # Recompute both descending pathways from the ten named rates.
    def actions(result):
        dn = d.normalize_rates(result["dn"])
        speed = (dn @ d.speed_means) * d.speed_weight
        turn = (dn @ d.steer_means) * d.steer_weight
        mean = torch.stack((speed.sum(-1) + d.speed_bias, turn.sum(-1) + d.turn_bias), -1)
        torch.testing.assert_close(mean, result["mean"], atol=2e-5, rtol=2e-5)
        return p._distribution(result["mean"]).mode(), speed, turn

    base, s0, t0 = actions(ref)
    act, s, t = actions(pred)
    out = {}
    for k, keep in strata(data):
        l2 = ((pred["mean"][keep] - ref["mean"][keep]) * (-p.log_std).exp()).square()
        diff = (act[keep] - base[keep]).abs()
        out[k] = dict(
            steps=int(keep.sum()),
            command_mean=act[keep].mean(0).tolist(),
            abs_delta=diff.mean(0).tolist(),
            max_delta=diff.amax(0).tolist(),
            command_sd=act[keep].std(0, unbiased=False).tolist(),
            kl=float(0.5 * l2.sum(-1).mean()),
            speed_delta=(s[keep] - s0[keep]).abs().mean(0).tolist(),
            turn_delta=(t[keep] - t0[keep]).abs().mean(0).tolist(),
            teacher_mae=(act[keep] - data["teacher"][keep]).abs().mean(0).tolist(),
        )
    return out


@torch.no_grad()
def run(args):
    start = time.monotonic()
    torch.set_num_threads(1)
    c = load_circuit(args.models, REGISTRY, args.parent, args.seed, args.device)
    p = c.policy
    original = changes(p)
    frozen = frozen_fingerprint(p)
    data, inputs = training_set(c, args.data, args.device)
    if {m["world"] for m in inputs} != {"v1compat", "wind"}:
        raise ValueError("require both training worlds")
    baseline, peak = reference(p, data, diagnostics=True)
    results = {"parent": dict(peak=peak, report=report(p, baseline, baseline, data))}
    for folder in args.vectors:
        card = restore_vectors(c, folder)
        model = folder.parent.name + "-" + folder.name
        updated = changes(p)
        trials = {"full": updated}
        for key in PLASTIC:
            trials["only_" + key] = {**original, key: updated[key]}
            if args.leave_out:
                trials["without_" + key] = {**updated, key: original[key]}
        for label, weights in trials.items():
            install(p, weights)
            part, peak = reference(p, data, diagnostics=True)
            values = report(p, baseline, part, data)
            key = model + "/" + label
            if key in results:
                raise ValueError("repeat model name")
            results[key] = dict(
                peak=peak, report=values, source=card["vectors"], dynamics=fingerprint(weights)
            )
            print(
                "DRIFT",
                key,
                *[round(x, 6) for x in values["wind/visible"]["abs_delta"]],
                *[round(x, 6) for x in values["wind/occluded"]["abs_delta"]],
                flush=True,
            )
    install(p, original)
    if frozen != frozen_fingerprint(p) or fingerprint(changes(p)) != fingerprint(original):
        raise ValueError("failed to restore parent")
    return dict(
        protocol=file_sha256(DEV),
        revision=args.revision,
        split="collect",
        parent=c.parent_digest,
        seed=args.seed,
        device=args.device,
        original=fingerprint(original),
        frozen=frozen,
        results=results,
        data=[m["sha256"] for m in inputs],
        seconds=time.monotonic() - start,
        speed=list(p.readout.speed_types),
        turn=list(p.readout.steer_types),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("data", "vectors"):
        parser.add_argument("--" + name, type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--parent", choices=PRIMARY, default="VO2")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--leave-out", action="store_true")
    args = parser.parse_args()
    print("AUDIT", write_new(args.out / "drift.json", run(args)))
