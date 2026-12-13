"""Post-hoc paired LC9 interventions. Never used in the controller or a world."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from flytrack_v3.circuit import fingerprint, load_circuit
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.deterministic import MatchedInference
from flytrack_v3.lesions import Perturbation, pathway

from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_io import save_state, write_new
from scripts.v3.odor_report import CELLS, check_reports, write_table
from scripts.v3.odor_timing import CONTROLS, EPS, PAST, POST


def matched_lc9(g):
    """Sample the maximum exact match in every body/side/sign/synapse stratum."""
    direct = pathway(g, "LC9", "DNp09")
    targets = np.isin(g.post, np.unique(g.post[direct]))
    choice = np.zeros(len(g.pre), dtype=bool)
    choice[direct] = True
    bins = defaultdict(lambda: ([], []))
    for edge in np.flatnonzero(targets):
        i = int(g.pre[edge])
        group = (
            int(g.node_ids[g.post[edge]]),
            int(g.side[i]),
            int(g.sign[i]),
            int(g.synapse_count[edge]),
        )
        bins[group][0 if choice[edge] else 1].append(int(edge))
    result = {"full_cut": direct}
    for seed in CONTROLS:
        rng = np.random.default_rng(seed)
        selected, control = [], []
        for _, (a, b) in sorted(bins.items()):
            n = min(len(a), len(b))
            if n:
                selected.extend(rng.choice(a, n, replace=False))
                control.extend(rng.choice(b, n, replace=False))
        if not selected or set(selected) & set(control):
            raise ValueError("no independent anatomical match")
        result[f"lc9_{seed}"] = np.sort(selected)
        result[f"control_{seed}"] = np.sort(control)
    return result


def paired(root, seed, p):
    rev = (root / "commit").read_text().strip()
    meta = []
    examples = []
    for cell in range(len(CELLS)):
        path = root / "cohort" / f"seed{seed}-{cell}"
        m, traj, _ = check_reports(path, seed, cell, rev)
        if m["weights"] != fingerprint(p.state_dict()):
            raise ValueError("wrong replay parent")
        with np.load(path / "replay.npz", allow_pickle=False) as z:
            start, code = z["start"], z["code"]
        ends = {w["source"]: i for i, w in enumerate(m["windows"]) if w["kind"] == "end"}
        for j, w in enumerate(m["windows"]):
            if w["kind"] != "visible_at_end":
                continue
            i = ends[w["source"]]
            r = m["rows"][w["source"]]
            if w["t"] != m["windows"][i]["t"] or r["scenario"] != "occlusion":
                raise ValueError("misaligned comparison")
            meta.append(
                dict(
                    world=r["world"],
                    motion=r["motion"],
                    seed=seed,
                    episode=r["episode_seed"],
                    outcome=r["outcome"],
                )
            )
            for slot in (i, j):
                index = m["windows"][slot]["row"]
                section = slice(w["t"] - PAST, w["t"] + POST)
                if not traj["live"][index, section].all():
                    raise ValueError("censored pair")
                examples.append((start[slot], code[slot], traj["command"][index, section]))
    states, codes, commands = [torch.tensor(np.stack(x)) for x in zip(*examples, strict=True)]
    return meta, states, codes.transpose(0, 1), commands.transpose(0, 1)


def replay(p, state, codes, operation=None):
    actions = []
    for x in codes:
        if operation is None:
            step = p.forward_code(x, state)
            state = step.central_state
            action = step.dist.mode()
        else:
            action, state, _ = operation.advance(p, x, state)
        actions.append(action)
    y = torch.stack(actions)
    if not y.isfinite().all():
        raise ValueError("unstable LC9 replay")
    return y


@torch.no_grad()
def run(args, seed):
    p = load_circuit(args.models, REGISTRY, "VO2", seed, args.device).policy
    before = fingerprint(p.state_dict())
    if args.prepared:
        data = torch.load(args.root / f"pairs{seed}.pt", weights_only=True, map_location="cpu")
        if data["weights"] != before or data["seed"] != seed:
            raise ValueError("wrong precomputed inputs")
        meta, state, code, original = data["samples"]
    else:
        meta, state, code, original = paired(args.root, seed, p)
    if args.pack:
        print(
            seed,
            len(meta),
            save_state(
                args.out / f"pairs{seed}.pt",
                dict(weights=before, seed=seed, samples=(meta, state, code, original)),
            ),
            flush=True,
        )
        return
    state, code, original = (x.to(args.device) for x in (state, code, original))
    control = replay(p, state, code)
    err = (control - original).abs().amax((0, 1)).tolist()
    print("CHECK", seed, len(meta), err, flush=True)
    if max(err) > EPS:
        raise ValueError("replay differs from stored commands")
    if args.verify_only:
        return
    cases = {"sham": None, **matched_lc9(p.graph), "restore": None}
    rows = []
    cuts = {}
    for name, edges in cases.items():
        op = Perturbation.create(p, cut=edges)
        result = replay(p, state, code, op)
        if edges is None:
            torch.testing.assert_close(result, control, rtol=0, atol=0)
        cuts[name] = op.description
        a = result[-20:].double().reshape(20, len(meta), 2, 2)
        dv = (a - control[-20:].double().reshape_as(a)).abs()
        for j, identity in enumerate(meta):
            row = {**identity, "arm": name}
            for index, mode in enumerate(("occ", "vis")):
                velocity = a[:, j, index, 0]
                row[mode] = velocity.mean().item()
                row["turn_" + mode] = a[:, j, index, 1].abs().mean().item()
                row["turn_change_" + mode] = dv[:, j, index, 1].mean().item()
                row["saturated_" + mode] = int(((velocity <= 0.005) | (velocity >= 0.495)).sum())
            rows.append(row)
    if before != fingerprint(p.state_dict()):
        raise ValueError("frozen model changed")
    table = write_table(args.out / f"seed{seed}.csv", rows)
    receipt = write_new(
        args.out / f"seed{seed}.json",
        dict(
            pairs=len(meta),
            weights=before,
            error=err,
            cuts=cuts,
            table=table,
            device=args.device,
            torch=str(torch.__version__),
        ),
    )
    print("VERIFIED", seed, receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--seed", type=int, choices=range(1, 6), nargs="+", default=list(range(1, 6))
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pack", action="store_true")
    group.add_argument("--prepared", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad(), MatchedInference() if args.device == "cuda" else ScipyInference():
        for n in args.seed:
            run(args, n)
