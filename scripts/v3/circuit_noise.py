"""Count exposure to each scenario before and after episode censoring, burn and sampling.

Only replay the minibatch RNG and training masks. The audit does not run an
actor or update a parameter. Both counts and normalized loss mass matter.
"""

import argparse
import time
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.chemistry import latents, pair_mask
from flytrack_v3.circuit import changes, fingerprint, install, load_circuit

from scripts.v2.evaluate_v2 import scenario_configs
from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_data import training_set
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import write_new
from scripts.v3.circuit_world import DEV, settings


def schedule(n, params, steps, device, saved):
    """Draw once per update in exactly the learner's order, including repeated indices."""
    rng = torch.Generator(device=device).manual_seed(params["seed"])
    draws = torch.stack(
        [torch.randint(n, (params["batch"],), generator=rng, device=device) for _ in range(steps)]
    )
    if not torch.equal(rng.get_state(), saved):
        raise ValueError("cannot reproduce training sampler")
    return draws


def loss_mass(counts, draws, selected):
    """Total fraction of the per-minibatch normalized loss weight in this cohort."""
    if counts.ndim != 1 or selected.shape != counts.shape or selected.dtype != torch.bool:
        raise ValueError("expected one selection and one sample count per sequence")
    all_counts = counts[draws].double()
    part = all_counts * selected[draws]
    total = all_counts.sum(1)
    return dict(
        sampled_steps=int(part.sum()),
        mass=float((part.sum(1) / total.clamp_min(1)).mean()),
        batches_with_steps=int((part.sum(1) > 0).sum()),
    )


def group_labels(manifests, cfg, device):
    worlds, cases, motions = [], [], []
    for m in manifests:
        n = len(m["episodes"])
        kinds = [k for k, count in enumerate(m["counts"]) for _ in range(count)]
        if len(kinds) != n or len(m["motion_wander"]) != n or len(m["counts"]) != 4:
            raise ValueError("inconsistent scenario counts")
        cases.extend(kinds)
        worlds.extend([cfg["worlds"].index(m["world"])] * n)
        motions.extend(m["motion_wander"])
    return tuple(torch.tensor(k, device=device) for k in (worlds, cases, motions))


def audit_round(p, data, inputs, cfg, card, state):
    fit = card["identity"]["fit"]
    burn = fit["burn"]
    world, scenario, wander = group_labels(inputs, cfg, data["code"].device)
    select = data["row"] < len(world)
    use = select & data["live"][:, burn]
    row = data["row"][use]
    live = data["live"][use, burn:]
    visible = live & ~data["occluded"][use, burn:]
    draws = schedule(len(row), fit, card["step"], row.device, state["sampler"])
    z = latents(data["teacher"][use, burn:], p.contract)
    clipped = (z.abs() >= 3.0 - 1e-5) & live[..., None]
    eligible = pair_mask(data, p.encoder.chemical_columns, burn=burn, delay=fit["delay"])[use]
    paired = eligible if fit["pair_weight"] else torch.zeros_like(eligible)
    column = card["history_fields"].index("pair_steps")
    counts = torch.tensor([row[column] for row in state["history"]])
    if not torch.equal(paired.sum(1)[draws].sum(1).cpu(), counts):
        raise ValueError("minibatches do not reproduce the recorded pair counts")
    bad_odor = (data["odor_valid"][use, burn:] <= 0) & live
    distance, bearing = data["kinematics"][use, burn:, :2].unbind(-1)
    tracked = (distance <= 2.0) & (bearing.abs() <= torch.pi / 4)
    by = {}
    for i, name in enumerate(cfg["worlds"]):
        for k, case in enumerate(cfg["scenarios"]):
            episodes = (world == i) & (scenario == k)
            group = episodes[row]
            raw = episodes[data["row"][select]]
            current = data["live"][select][raw]
            n = int(episodes.sum())
            entry = dict(
                episodes=n,
                wander=int(wander[episodes].sum()),
                curve=n - int(wander[episodes].sum()),
                live=int(current.sum()),
                contacts=int((current & (data["hits"][select][raw] > 0)).sum()),
                windows=int(group.sum()),
                after_burn=int(live[group].sum()),
                dropped_odor=int(bad_odor[group].sum()),
                clipped=clipped[group].sum((0, 1)).tolist(),
                visible_steps=int(visible[group].sum()),
                visible_tracked=int((visible & tracked)[group].sum()),
                visible_near=int((visible & (distance <= 1))[group].sum()),
                visible_low_speed=int((visible & (z[..., 0] < -2.99999))[group].sum()),
                visible_high_speed=int((visible & (z[..., 0] > 2.99999))[group].sum()),
                visible_turn_limit=int((visible & clipped[..., 1])[group].sum()),
                visible_turn_limit_tracked=int((visible & clipped[..., 1] & tracked)[group].sum()),
                visible_turn_limit_untracked=int(
                    (visible & clipped[..., 1] & ~tracked)[group].sum()
                ),
                visible_slow_and_near=int(
                    (visible & (distance <= 1) & (z[..., 0] < -2.99999))[group].sum()
                ),
                sampled_windows=int(group[draws].sum()),
                nll=loss_mass(live.sum(1), draws, group),
                visible=loss_mass(visible.sum(1), draws, group),
                pair=loss_mass(paired.sum(1), draws, group),
                potential_pair_steps=int(eligible[group].sum()),
            )
            if case != "occlusion" and eligible[group].any():
                raise ValueError("mislabelled counterfactual")
            by[f"{name}/{case}"] = entry
    if sum(v["live"] for v in by.values()) != card["identity"]["samples"]:
        raise ValueError("live sample count differs from original fit")
    return dict(by=by, steps=card["step"], verified_sampler=True, fit=fit, vectors=card["vectors"])


def audit(c, chain, folders, cfg):
    p = c.policy
    initial = changes(p)
    data, inputs = training_set(c, folders, p.log_std.device)
    if len(chain) != 4 or len(inputs) != 8:
        raise ValueError("need all four rounds and both worlds")
    reports = []
    previous = None
    for i, folder in enumerate(chain):
        parts = inputs[: 2 * i + 2]
        original = fingerprint(changes(p))
        card = restore_vectors(c, folder)
        info = card["identity"]
        path = folder / "checkpoint.pt"
        if (
            info["original"] != original
            or info["warm_start"] != previous
            or info["data"] != [m["sha256"] for m in parts]
            or info["device"] != p.log_std.device.type
            or info["torch"] != str(torch.__version__)
            or file_sha256(path) != card["checkpoint"]
            or {m["world"] for m in parts[-2:]} != set(cfg["worlds"])
            or any(m["source"] != original for m in parts[-2:])
        ):
            raise ValueError("data order, model, checkpoint or environment mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["identity"] != info
            or state["step"] != card["step"]
            or fingerprint(state["weights"]) != card["dynamics"]
        ):
            raise ValueError("invalid training state")
        record = audit_round(p, data, parts, cfg, card, state)
        record.update(data=info["data"], checkpoint=card["checkpoint"])
        reports.append(record)
        previous = card["vectors"]
        print(
            "NOISE",
            folder.parent.name,
            [
                (k, round(v["nll"]["mass"], 5), v["pair"]["sampled_steps"])
                for k, v in record["by"].items()
                if k.endswith("noise")
            ],
            flush=True,
        )
    install(p, initial)
    return reports


def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    cfg, protocol = settings()
    c = load_circuit(args.models, REGISTRY, "VO2", args.seed, args.device)
    first = audit(c, args.chain, args.data, cfg)
    second = audit(c, args.alternate_chain, args.alternate_data, cfg)
    return dict(
        split="collect",
        protocol=file_sha256(DEV),
        revision=args.revision,
        verified_per_update_pair_counts=True,
        seed=args.seed,
        parent=c.parent_digest,
        noise=scenario_configs(cfg["noise_scale"], protocol)["noise"],
        first=first,
        second=second,
        seconds=time.monotonic() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for prefix in ("", "alternate-"):
        parser.add_argument("--" + prefix + "chain", type=Path, nargs=4, required=True)
        parser.add_argument("--" + prefix + "data", type=Path, nargs=8, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    print("SAMPLES", write_new(args.out / "samples.json", run(args)))
