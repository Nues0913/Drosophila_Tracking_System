"""Check fourth-round single-factor claims on common, full sensory histories.

Each actor starts at its own rest. The VO2 variance is common to every report.
Scenario labels and training-only supervision are used for measurement only.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.chemistry import latents
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint, install, load_circuit
from flytrack_v3.plasticity import Fit

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_data import training_set
from scripts.v3.circuit_factor import checkpoint
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_history import reference
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_noise import audit_round, group_labels
from scripts.v3.circuit_scale_audit import summarize
from scripts.v3.circuit_world import DEV, settings

FACTORS = dict(
    chemical_factor=1, pair_weight=0, turn_scale="initial", visible_huber=1, tau_factor=10
)


def matched(control, other, ref_state, state):
    """Older checkpoints omit fields that default to an inactive loss."""
    primary = control["identity"]
    alt = other["identity"]
    for record in (control, other):
        if (
            record["step"] != 96
            or not record["audit"]["neutral"]["eligible"]
            or record["replay"]["restoration_error"] != 0
            or record["identity"]["refresh_every"] != 48
            or record["identity"].get("algorithm")
        ):
            raise ValueError("ineligible training history")
    ignore = {"revision", "fit"}

    def key(info):
        return {k: v for k, v in ({"reference": None} | info).items() if k not in ignore}

    if key(primary) != key(alt) or not torch.equal(ref_state["sampler"], state["sampler"]):
        raise ValueError("changed setting, history, or sampler")
    base = asdict(Fit(**primary["fit"]))
    trial = asdict(Fit(**alt["fit"]))
    diff = {k: v for k, v in trial.items() if base[k] != v}
    if len(diff) != 1:
        raise ValueError("require exactly one factor")
    name, value = next(iter(diff.items()))
    if name not in FACTORS or value != FACTORS[name]:
        raise ValueError("unregistered factor")
    if not base["visible_kl"] and name != "turn_scale":
        raise ValueError("only turn precision was registered for the first control")
    return name


def masks(data, inputs, cfg):
    live = data["live"]
    world, scenario, _ = group_labels(inputs, cfg, live.device)
    row = data["row"]
    if not torch.equal(world[row], data["world"]):
        raise ValueError("misaligned world label")
    visible = live & ~data["occluded"]
    hidden = live & data["occluded"]
    result = {"all/visible": visible, "all/hidden": hidden}
    covered = torch.zeros_like(live)
    for i, w in enumerate(cfg["worlds"]):
        for j, s in enumerate(cfg["scenarios"]):
            group = ((world[row] == i) & (scenario[row] == j))[:, None]
            if s != "occlusion" and (group & hidden).any():
                raise ValueError("unexpected missing vision")
            for key, mask in (("visible", visible), ("hidden", hidden)):
                if s != "occlusion" and key == "hidden":
                    continue
                part = group & mask
                if not part.any() or (part & covered).any():
                    raise ValueError("empty or overlapping training stratum")
                result[f"{w}/{s}/{key}"] = part
                covered |= part
    if not torch.equal(covered, live):
        raise ValueError("missing training history")
    return result


def evaluate(policy, data, groups, ref, ctrl, pred):
    command = policy._distribution(pred).mode()
    target = latents(data["teacher"], policy.contract)
    report = {}
    refs = {k: policy._distribution(x).mode() for k, x in (("parent", ref), ("control", ctrl))}
    for label, keep in groups.items():
        out = summarize(policy, pred, target, keep)
        y = command[keep].double()
        truth = data["teacher"][keep].double()
        entry = dict(
            steps=out["steps"],
            nll=out["scales"]["inherited"]["nll"],
            nll_terms=out["scales"]["inherited"]["nll_terms"],
            teacher_mae=(y - truth).abs().mean(0).tolist(),
            mean_action=y.mean(0).tolist(),
        )
        for key, query in refs.items():
            delta = y - query[keep].double()
            entry[key] = dict(
                signed=delta.mean(0).tolist(),
                absolute=delta.abs().mean(0).tolist(),
                p95=delta.abs().quantile(0.95, dim=0).tolist(),
            )
        report[label] = entry
    return report


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    cfg, _ = settings()
    circuit = load_circuit(args.models, REGISTRY, "VO2", 1, args.device)
    p = circuit.policy
    original, frozen = changes(p), frozen_fingerprint(p)
    data, inputs = training_set(circuit, args.data, args.device)
    groups = masks(data, inputs, cfg)
    parent, parent_peak = reference(p, data)
    start = restore_vectors(circuit, args.start)
    before, before_peak = reference(p, data)
    control = restore_vectors(circuit, args.control)
    state0 = checkpoint(args.control, control)
    info = control["identity"]
    params = Fit(**info["fit"])
    if (
        params.visible_kl not in (0, 32)
        or params != Fit(lr=1e-4, chemical_factor=10, visible_kl=params.visible_kl)
        or info["warm_start"] != start["vectors"]
        or info["original"] != start["dynamics"]
        or info.get("reference") != (circuit.initial_dynamics if params.visible_kl else None)
        or info["data"] != [m["sha256"] for m in inputs]
        or [m["world"] for m in inputs] != ["wind", "v1compat"] * 4
        or any(m["source"] != start["dynamics"] for m in inputs[-2:])
        or info["device"] != p.log_std.device.type
        or info["torch"] != str(torch.__version__)
        or info["chunk"] != 80
    ):
        raise ValueError("require fourth-round paired observations and a registered control")
    base, peak = reference(p, data)
    ref, ctrl = parent["mean"], base["mean"]
    results = {}
    for key, pred, maximum in (
        ("parent", ref, parent_peak),
        ("start", before["mean"], before_peak),
        ("control", ctrl, peak),
    ):
        results[key] = dict(peak=maximum, cells=evaluate(p, data, groups, ref, ctrl, pred))
    results["control"]["sampling"] = audit_round(p, data, inputs, cfg, control, state0)
    for folder in args.trials:
        card = restore_vectors(circuit, folder)
        state = checkpoint(folder, card)
        name = matched(control, card, state0, state)
        if name in results:
            raise ValueError("repeated factor")
        sample = audit_round(p, data, inputs, cfg, card, state)
        y, maximum = reference(p, data)
        cells = evaluate(p, data, groups, ref, ctrl, y["mean"])
        if frozen_fingerprint(p) != frozen:
            raise ValueError("changed fixed parameters")
        results[name] = dict(
            peak=maximum,
            cells=cells,
            sampling=sample,
            checkpoint=card["checkpoint"],
            dynamics=card["dynamics"],
            revision=card["identity"]["revision"],
        )
        print("EFFECT", name, cells["wind/noise/visible"]["teacher_mae"], flush=True)
    expected = set(FACTORS) if params.visible_kl else {"turn_scale"}
    if set(results) != {"parent", "start", "control", *expected}:
        raise ValueError("incomplete study")
    install(p, original)
    if fingerprint(changes(p)) != circuit.initial_dynamics or frozen_fingerprint(p) != frozen:
        raise ValueError("failed to restore parent")
    return dict(
        split="collect",
        seed=1,
        parent=circuit.parent_digest,
        control=control["checkpoint"],
        start=start["checkpoint"],
        frozen=frozen,
        protocol=file_sha256(DEV),
        revision=args.revision,
        log_std=p.log_std.tolist(),
        data=info["data"],
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "out", "start", "control"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs=8, required=True)
    parser.add_argument("--trials", type=Path, nargs="+", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    print("MARGINS", write_new(args.out / "margins.json", run(args)))
