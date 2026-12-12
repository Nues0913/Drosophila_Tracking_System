"""Local, signed voltage-to-latent sensitivities at the neutral operating point.

This analysis never modifies any action or supplies extra state. It holds the
slope of the neural nonlinearity fixed. The measured derivative is neither a
memory capacity nor a guarantee of response during a nonstationary episode.
"""

import argparse
from pathlib import Path

import torch
from flytrack_core.contracts import GROUP_OLFACTORY, GROUP_VISUAL, GROUP_WIND, file_sha256
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint, install, load_circuit

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV

STEPS = (0, 1, 5, 10, 20, 40, 80, 160, 320, 480, 600)


def adjoint(wt, decay, slope, gradient):
    """For v' = a*v + (1-a)*(W*r(v)+b), apply the exact transpose differential."""
    return decay * gradient + slope * (wt @ ((1 - decay) * gradient))


def groups(p):
    core = p.core
    src = torch.as_tensor(p.graph.input_mask.astype("int64"))
    tau = core.time_constants().detach()
    slow = int(tau.argmax())
    masks = {
        "all": torch.ones_like(src, dtype=torch.bool),
        "visual": (src & GROUP_VISUAL) != 0,
        "odor": (src & GROUP_OLFACTORY) != 0,
        "wind": (src & GROUP_WIND) != 0,
        "slowest": core.node_type == slow,
    }
    names = list(p.graph.type_names)
    for name in ("PFL3", "PFNa", "DNb05", "DNp09"):
        masks[name] = core.node_type == names.index(name)
    seeds = masks["visual"] | masks["odor"] | masks["wind"]
    if (
        not all(m.any() for m in masks.values())
        or not torch.equal(seeds.nonzero().flatten(), p.projection.seed_indices)
        or int(seeds.sum()) != sum(int(masks[k].sum()) for k in ("visual", "odor", "wind"))
    ):
        raise ValueError("inconsistent sensory or cell labels")
    return masks, str(names[slow]), float(tau[slow])


def adjoint_inputs(p, voltage):
    core = p.core
    layout = core.csr
    values = core.weight_values()[layout.transpose_order].double()
    n = core.n_nodes
    wt = torch.sparse_csr_tensor(
        layout.transpose_crow, layout.transpose_columns, values, size=(n, n)
    )
    tau = core.time_constants()[core.node_type, None].double()
    decay = (-core.neural_dt / tau).exp()
    arg = p.config.activation_beta * voltage.double().T
    slope = torch.where(arg > 20, 1.0, arg.sigmoid())
    dn = p.readout
    if dn.node_indices.shape != (10,):
        raise ValueError("expected exactly ten descending neurons")
    speed = dn.speed_means.double() @ dn.speed_weight.double()
    steering = dn.steer_means.double() @ dn.steer_weight.double()
    mapping = torch.stack((speed, steering), 1) / dn.rate_scale.double().reshape(-1, 1)
    gradient = voltage.new_zeros((n, 2), dtype=torch.float64)
    gradient[dn.node_indices] = mapping * slope[dn.node_indices]
    return wt, decay, slope, gradient


def actual_gradient(p, code, voltage):
    """Differentiate one true control step, including all five nonlinear substeps."""
    v = voltage.detach().requires_grad_()
    mean = p.forward_code(code, v).dist.mean
    return torch.stack(
        [torch.autograd.grad(mean[0, i], v, retain_graph=(i == 0))[0].flatten() for i in (0, 1)],
        1,
    ).double()


def profile(values, steps=STEPS):
    """Each rank-2 input has one row per control step and one column per latent."""
    if values.shape != (steps[-1] + 1, 2) or not values.isfinite().all() or (values < 0).any():
        raise ValueError("incomplete or nonfinite horizon")
    peak, at = values.max(0)
    ratio = values / torch.where(peak > 0, peak, 1)
    return dict(
        peak=peak.tolist(),
        peak_step=at.tolist(),
        samples={str(i): dict(norm=values[i].tolist(), fraction=ratio[i].tolist()) for i in steps},
    )


def measure(p):
    core = p.core
    if (
        core.substeps != 5
        or abs(core.neural_dt - 0.01) > 1e-10
        or p.log_std.device.type != "cpu"
        or any(x.requires_grad or x.grad is not None for x in p.parameters())
    ):
        raise ValueError("require frozen CPU policy at 100 Hz")
    before = fingerprint(changes(p)), frozen_fingerprint(p)
    masks, slow, tau = groups(p)
    code = p.input_norm.neutral_code()
    voltage = p._bias_state(1, p.log_std.device)
    with torch.no_grad():
        for step in range(1280):
            if step == 1120:
                previous = voltage.clone()
            voltage = p.forward_code(code, voltage).central_state
        drift = float((voltage - previous).abs().max())
        if not voltage.isfinite().all() or drift > 0.01:
            raise ValueError("unstable neutral history")
        wt, decay, slope, grad = adjoint_inputs(p, voltage)
        drive = p.projection(p.input_norm(code, p.encoder.enabled))
        drive = drive.T.double() + core.bias[core.node_type, None].double()
        recurrent = wt.transpose(0, 1) @ core.rates(voltage.double()).T
        residual = float(((1 - decay) * (drive + recurrent - voltage.double().T)).abs().max())
    actual = actual_gradient(p, code, voltage)
    membership = torch.stack(list(masks.values())).double()
    observations = [membership @ grad.square()]
    for i in range(1, STEPS[-1] + 1):
        for _ in range(core.substeps):
            grad = adjoint(wt, decay, slope, grad)
        if i == 1:
            error = (grad - actual).norm(dim=0) / actual.norm(dim=0).clamp_min(1e-20)
            if not error.isfinite().all() or error.max() > 1e-4:
                raise ValueError(f"first-step differential disagrees with the actor: {error}")
        observations.append(membership @ grad.square())
    if before != (fingerprint(changes(p)), frozen_fingerprint(p)):
        raise ValueError("unexpected state mutation")
    values = torch.stack(observations).sqrt()
    return dict(
        dynamics=before[0],
        frozen=before[1],
        slowest=slow,
        tau_s=tau,
        drift_8s=drift,
        one_substep_residual=residual,
        relative_error_first_step=error.tolist(),
        groups={
            name: dict(nodes=int(mask.sum()), **profile(values[:, i]))
            for i, (name, mask) in enumerate(masks.items())
        },
    )


def run(args):
    torch.set_num_threads(1)
    c = load_circuit(args.models, REGISTRY, "VO2", 1)
    p = c.policy.requires_grad_(False)
    init = changes(p)
    results = {}
    for folder in [None, *args.vectors]:
        key = "parent" if folder is None else f"{folder.parent.name}/{folder.name}"
        if key in results:
            raise ValueError("duplicate measurements")
        card = restore_vectors(c, folder) if folder else None
        if card is not None and not card["audit"]["neutral"]["eligible"]:
            raise ValueError("ineligible quiet test")
        record = measure(p)
        if card:
            record.update(checkpoint=card["checkpoint"], vectors=card["vectors"])
        results[key] = record
        print(
            "LOCAL",
            key,
            record["slowest"],
            record["one_substep_residual"],
            record["relative_error_first_step"],
            record["groups"]["all"]["samples"]["600"],
            flush=True,
        )
    install(p, init)
    if fingerprint(changes(p)) != c.initial_dynamics:
        raise ValueError("failed to restore parent")
    return dict(
        study="neutral-local-derivative",
        dt_s=0.05,
        seed=1,
        labels=["speed_latent", "turn_latent"],
        parent=c.parent_digest,
        protocol=file_sha256(DEV),
        revision=args.revision,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--vectors", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print("HORIZON", write_new(args.out, run(args)))
