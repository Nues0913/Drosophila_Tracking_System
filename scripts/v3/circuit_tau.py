"""Audit effective time constants, warm-start lineage and the actual Adam budget.

For a single coordinate in Adam, Cauchy-Schwarz bounds |m_hat|/sqrt(v_hat)
by sqrt(sum(w1_i**2/w2_i)). All weights are bias-corrected. The resulting
real-arithmetic bound is independent of gradient signs and magnitudes. A
positive epsilon can only reduce the step. Projection around the common
parent can only decrease distance to that parent.
"""

import argparse
import math
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import PLASTIC, changes, fingerprint, load_circuit

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_ppo import check_history

TAU = PLASTIC[2]


def adam_bound(rates, betas):
    b1, b2 = betas
    if not (0 < b1 < 1 and b1**2 < b2 < 1 and len(rates)):
        raise ValueError("expected a fresh Adam optimizer with ordinary betas")
    q = b1**2 / b2
    limit = 0.0
    for i, lr in enumerate(rates, 1):
        if not 0 <= lr < math.inf:
            raise ValueError("invalid learning rate")
        correction = (1 - b1) / (1 - b1**i)
        history = (1 - b2**i) / (1 - b2)
        limit += lr * correction * math.sqrt(history * (1 - q**i) / (1 - q))
    return limit


def budget(state, card):
    ident = state["identity"]
    opt = state["optimizer"]
    only = ident.get("fit", {}).get("coordinates") == "tau"
    if len(opt["param_groups"]) != (1 if only else 3):
        raise ValueError("require the registered ordered plastic groups")
    group = opt["param_groups"][-1]
    (index,) = group["params"]
    item = opt["state"][index]
    if (
        item["exp_avg"].shape != state["weights"][TAU].shape
        or group["weight_decay"] != 0
        or group["amsgrad"]
        or group["eps"] <= 0
        or len(state["history"]) != state["step"]
    ):
        raise ValueError("unexpected Adam state")
    if "fit" in ident:
        cfg = ident["fit"]
        rates = [cfg["lr"] * cfg["tau_factor"]] * state["step"]
        column = card["history_fields"].index(TAU)
        norms = [v[column] for v in state["history"]]
        gradient = sum(norms) / len(norms)
    else:
        cfg = ident["circuit_limits"]
        schedule = ident["config"]
        check_history(state["history"], schedule, state["step"])
        gradient = None
        rates = [
            row["actor_lr"] * cfg["tau_factor"]
            for row in state["history"]
            if row["actor_lr"] > 0
            for _ in range(int(row["epochs_run"]) * schedule["minibatches"])
        ]
    if not rates or len(rates) != int(item["step"]) or not math.isclose(rates[-1], group["lr"]):
        raise ValueError("optimizer count or learning rate mismatch")
    return dict(
        steps=len(rates),
        betas=list(group["betas"]),
        factor=cfg["tau_factor"],
        radius=cfg["tau_radius"],
        rate_sum=sum(rates),
        max_rate=max(rates),
        max_theta_distance=adam_bound(rates, group["betas"]),
        gradient_norm_mean=gradient,
        coordinates_with_second_moment=int(item["exp_avg_sq"].count_nonzero()),
    )


def describe(p, parent, previous, limit):
    theta = p.core.tau_theta.detach().double()
    tau = p.core.time_constants().detach()
    names = list(p.graph.type_names)
    slowest = int(tau.argmax())
    dz = theta - parent
    needed = math.log(math.expm1(p.config.tau_max_s - p.config.tau_min_s))
    available = p.config.tau_min_s + torch.nn.functional.softplus(parent + limit)
    slope = theta.sigmoid()
    selected = [names[slowest], "PFL3", "PFNa", "DNb05", "DNp09", "VA2_adPN", "DNa02"]
    details = {}
    for cell in selected:
        i = names.index(cell)
        details[cell] = dict(
            theta=float(theta[i]),
            tau_s=float(tau[i]),
            derivative=float(slope[i]) if theta[i] < needed else 0.0,
            delta_theta=float(dz[i]),
            incoming_delta=float(theta[i] - previous[i]),
        )
    if dz.abs().max() > limit + 0.001:
        raise ValueError("weights inconsistent with Adam budget")
    return dict(
        slowest=names[slowest],
        cells=details,
        cap_hits=int((tau == p.config.tau_max_s).sum()),
        raw_change_max=float(dz.abs().max()),
        incoming_change_max=float((theta - previous).abs().max()),
        tau_range_s=[float(tau.min()), float(tau.max())],
        tau_quantiles_s=torch.quantile(tau, torch.tensor([0.5, 0.9, 0.99])).tolist(),
        minimum_theta_gap_to_cap=float(needed - theta.max()),
        nominal_ceiling_s=min(float(available.max()), p.config.tau_max_s),
        counts_over_1s=int((tau > 1.0).sum()),
        type_count=len(tau),
        accumulated_bound=limit,
    )


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    c = load_circuit(args.models, REGISTRY, "VO2", args.seed)
    p = c.policy
    parent = p.core.tau_theta.double().clone()
    stages = [describe(p, parent, parent, 0)]
    limit = 0.0
    previous_vector = None
    for folder in args.chain:
        previous = p.core.tau_theta.double().clone()
        original = fingerprint(changes(p))
        card = restore_vectors(c, folder)
        ident = card["identity"]
        path = folder / "checkpoint.pt"
        if (
            file_sha256(path) != card["checkpoint"]
            or ident["warm_start"] != previous_vector
            or ident["original"] != original
        ):
            raise ValueError("need consecutive completed rounds")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["identity"] != ident
            or state["step"] != card["step"]
            or fingerprint(state["weights"]) != card["dynamics"]
        ):
            raise ValueError("inconsistent checkpoint")
        actual = budget(state, card)
        limit += actual["max_theta_distance"]
        report = describe(p, parent, previous, limit)
        if report["incoming_change_max"] > actual["max_theta_distance"] + 0.001:
            raise ValueError("implausible per-stage movement")
        report.update(
            budget=actual,
            checkpoint=card["checkpoint"],
            vectors=card["vectors"],
            folder=folder.parent.name + "/" + folder.name,
        )
        stages.append(report)
        previous_vector = card["vectors"]
        print(
            "TAU",
            report["folder"],
            report["slowest"],
            report["tau_range_s"][1],
            report["nominal_ceiling_s"],
            report["raw_change_max"],
            actual["rate_sum"],
            flush=True,
        )
    return dict(
        parent=c.parent_digest,
        seed=args.seed,
        log_std=p.log_std.tolist(),
        initial_log_std=p.config.log_std_init,
        stages=stages,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=Path, nargs="+", required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print("BUDGET", write_new(args.out, run(args)))
