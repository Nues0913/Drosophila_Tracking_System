"""Turn secant rankings into predeclared, independently testable interventions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, frozen_fingerprint
from flytrack_v3.lesions import (
    NoMatch,
    Perturbation,
    _assign,
    _totals,
    absolute_weights,
    cells,
    matched_cells,
)

from scripts.v3.circuit_io import read, write_file, write_new
from scripts.v3.circuit_world import episode_numbers, settings
from scripts.v3.step2_report import require
from scripts.v3.temporal_credit import reciprocal
from scripts.v3.temporal_data import load_a3
from scripts.v3.temporal_memory import (
    SEEDS,
    cue,
    intervention_metadata,
    quantify,
    response,
    verify,
)
from scripts.v3.temporal_rollout import OFFSETS, WORLDS, N


def edge_controls(p, slots):
    """Same postsynaptic cell. Do not accept a direct return in a control slot."""
    g = p.graph
    reverse = reciprocal(g)
    require(
        reverse[slots].all() and len(np.unique(g.post[slots])) == len(slots),
        "edge targets outside reciprocal set",
    )
    totals = _totals(g, absolute_weights(p), slots)
    choices = []
    for j in slots:
        keep = (
            ~reverse
            & (g.pre != g.post)
            & (g.post == g.post[j])
            & (g.side[g.pre] == g.side[g.pre[j]])
            & (g.sign[g.pre] == g.sign[g.pre[j]])
        )
        ratio = g.synapse_count / g.synapse_count[j]
        choices.append(np.flatnonzero(keep & (ratio >= 0.8) & (ratio <= 1.25)))
    chosen = []
    for seed in SEEDS:
        matches = _assign(slots, choices, totals, seed, previous=chosen)
        require(
            np.array_equal(g.post[matches], g.post[slots]) and not reverse[matches].any(),
            "control does not respect return-edge isolation",
        )
        yield seed, matches
        chosen.append(matches)


def condition_table(p, ranking):
    g = p.graph
    result = {}
    why = {}
    for v in ranking["cells"]:
        key = "state/" + v["name"]
        indices = cells(g, v["name"])
        require(v["bodies"] == g.node_ids[indices].tolist(), "different candidate")
        result[key] = indices
        known = set()
        for seed in SEEDS:
            try:
                ids = matched_cells(g, indices, seed, p.readout.node_indices.numpy())
                if tuple(ids) in known:
                    why[key] = "fewer than three distinct controls"
                    continue
                known.add(tuple(ids))
                result[f"matched_{key}/{seed}"] = ids
            except NoMatch as e:
                why[key] = str(e)
                continue
    for v in ranking["edges"]:
        key = "feedback/" + v["source"] + "->" + v["recipient"]
        slots = np.array(v["slots"])
        src = g.type_names[g.type_index[g.pre[slots]]]
        dst = g.type_names[g.type_index[g.post[slots]]]
        require(np.all(src == v["source"]) and np.all(dst == v["recipient"]), "wrong edge class")
        result[key] = Perturbation.create(p, cut=slots)
        try:
            for seed, alternative in edge_controls(p, slots):
                result[f"matched_{key}/{seed}"] = Perturbation.create(
                    p, cut=alternative, matched_to=slots
                )
        except NoMatch as e:
            why[key] = str(e)
    return result, why


def metadata(p, ranking, table, why):
    return dict(
        ranking=ranking["digest"],
        unmatched=why,
        frozen=frozen_fingerprint(p),
        dynamics=fingerprint(changes(p)),
        entries={k: intervention_metadata(p, v) for k, v in table.items()},
    )


def selection(wave, credit):
    p = load_a3(wave)
    r = read(credit / "ranking.json")
    require(r["digest"] == file_sha256(credit / "credit.npz"), "different attribution file")
    interventions, why = condition_table(p, r)
    return p, interventions, metadata(p, r, interventions, why)


def inputs(root, world, motion, p):
    cfg, _ = settings()
    folder = root / world / "collect"
    path = folder / (motion + ".npz")
    note = read(path.with_suffix(".json"))
    offset = OFFSETS["collect"][motion]
    seeds = episode_numbers(cfg, "collect", 1, offset, N)
    require(
        note["digest"] == file_sha256(path) and note["seeds"] == seeds and note["offset"] == offset,
        "wrong collect packet",
    )
    with np.load(path, allow_pickle=False) as d:
        require(
            d["seed"].tolist() == seeds
            and d["code"].shape == (760, N, 298)
            and d["wander"].tolist() == [motion == "wander"] * N,
            "unpaired episodes",
        )
        valid = d["live"][:280].all(0)
        x = torch.from_numpy(d["code"][:280].copy())
        reference = np.concatenate((d["action"][199:280], d["dn"][199:280]), axis=2)
    return x, reference, valid, seeds, note


@torch.no_grad()
def replicate(p, plans, root, world, motion, out):
    x, reference, valid, seeds, note = inputs(root, world, motion, p)
    sham = Perturbation.create(p)
    starts, stream = cue(p, x)
    condition = starts["both"]
    require(valid.any() and torch.equal(stream[:, :N], stream[:, N:]), "asymmetric common stream")
    # Replay at the original width once to check that splitting a batch did not
    # alter the stimulus. Never select on magnitude, intervention effect or label.
    trim = np.tile(valid, 2)
    records = {}

    def compare(name, intervention):
        z, _ = response(p, condition, stream, sham, intervention)
        records[name] = z[:, trim]

    compare("sham", sham)
    size = int(valid.sum())
    errors = {"reference": verify(records["sham"][:, :size], reference[:, valid])}
    compare("equal", np.arange(p.graph.n_nodes))
    errors["equal"] = verify(*np.split(records["equal"], 2, axis=1))
    for name, arm in plans.items():
        compare(name, arm)
        print(world, motion, name, flush=True)
    restored, _ = response(p, condition, stream, sham, Perturbation.create(p))
    errors["restore"] = verify(restored[:, trim], records["sham"])
    names = {k: f"response_{i}" for i, k in enumerate(records)}
    data = {names[k]: v for k, v in records.items()}
    out.mkdir(parents=True, exist_ok=False)
    digest = write_file(out / "responses.npz", lambda f: np.savez_compressed(f, **data))
    write_new(
        out / "summary.json",
        dict(
            world=world,
            motion=motion,
            n=size,
            available=N,
            errors=errors,
            seeds=np.array(seeds)[valid].tolist(),
            origin=note,
            digest=digest,
            mapping=names,
            measurements=quantify(records, slice(None)),
        ),
    )
    print("complete", world, motion, digest, flush=True)


def group(out, world):
    data = []
    meta = []
    for motion in OFFSETS["collect"]:
        folder = out / world / motion
        note = read(folder / "summary.json")
        path = folder / "responses.npz"
        require(
            note["digest"] == file_sha256(path)
            and note["world"] == world
            and note["motion"] == motion,
            "wrong replication",
        )
        with np.load(path, allow_pickle=False) as z:
            data.append({k: z[v] for k, v in note["mapping"].items()})
        meta.append(note)
    require(
        data[0].keys() == data[1].keys() and not set(meta[0]["seeds"]) & set(meta[1]["seeds"]),
        "incomplete or duplicate replication",
    )
    result = {}
    for k in data[0]:
        a, b = np.split(data[0][k], 2, axis=1)
        c, d = np.split(data[1][k], 2, axis=1)
        result[k] = np.concatenate((a, c, b, d), axis=1)
    write_new(
        out / world / "summary.json",
        dict(n=sum(m["n"] for m in meta), world=world, measurements=quantify(result, slice(None))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for s in ("wave", "credit", "trajectories", "out"):
        parser.add_argument(s, type=Path)
    parser.add_argument("--world", choices=WORLDS)
    parser.add_argument("--motion", choices=OFFSETS["collect"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    p, work, plan = selection(args.wave, args.credit)
    key = args.out / "design.json"
    if args.world is None:
        write_new(key, plan)
        return
    # Account for numpy arrays in the perturbation descriptions.
    require(plan == read(key), "candidate selection or matching changed")
    for motion in [args.motion] if args.motion else OFFSETS["collect"]:
        replicate(p, work, args.trajectories, args.world, motion, args.out / args.world / motion)
    require(
        frozen_fingerprint(p) == plan["frozen"] and fingerprint(changes(p)) == plan["dynamics"],
        "changed control model",
    )
    if not args.motion:
        group(args.out, args.world)


if __name__ == "__main__":
    main()
