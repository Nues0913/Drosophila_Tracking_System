"""Pre-inference matching for the frozen, isolated seed-1 compass extension."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import changes, fingerprint, load_circuit
from flytrack_v3.lesions import (
    NoMatch,
    _assign,
    _balance,
    _totals,
    absolute_weights,
    cells,
    matched_cells,
)

from scripts.v3.b_foundation import B_SOURCE
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import ROOT, write_new

ADDED = {"PEN_a(PEN1)": 20, "PEN_b(PEN2)": 22, "PEG": 18, "Delta7": 42}
CONTROL_SEEDS = (3901, 3902, 3903)


def slots(g, added, epg):
    """One slot per recipient, only on the added-to-EPG side of two-neuron cycles."""
    pre, post, counts = g.pre, g.post, g.synapse_count
    sources = np.isin(pre, added)
    families = np.flatnonzero(sources & np.isin(post, epg))
    returns = np.flatnonzero(np.isin(pre, epg) & np.isin(post, added))
    lookup = {(int(post[i]), int(pre[i])): int(i) for i in returns}
    if len(lookup) != len(returns) or len(
        set(zip(pre[families], post[families], strict=True))
    ) != len(families):
        raise ValueError("duplicate directed slot")
    reverse = {
        int(i): lookup[int(pre[i]), int(post[i])]
        for i in families
        if (int(pre[i]), int(post[i])) in lookup
    }
    other = np.setdiff1d(families, list(reverse))
    candidates = {}

    def gap(i, j):
        x, y = int(counts[i]), int(counts[j])
        return Fraction(max(x, y), min(x, y))

    for i in reverse:
        u = pre[i]
        v = pre[other]
        k = counts[other].astype(np.int64)
        keep = (
            (post[other] == post[i])
            & (g.side[v] == g.side[u])
            & (g.sign[v] == g.sign[u])
            & (g.type_index[v] == g.type_index[u])
            & (k * 5 >= 4 * int(counts[i]))
            & (k * 4 <= 5 * int(counts[i]))
        )
        if keep.any():
            candidates[i] = sorted(map(int, other[keep]), key=lambda j: (gap(i, j), j))

    # Same anatomy-only priority as feedback_sets. No outcomes or fitted weights enter selection.
    def priority(i):
        top = candidates[i][:3]
        return -len(top), sum(gap(i, j) for j in top), -int(counts[i]), i

    targets = {}
    for i in sorted(candidates, key=priority):
        targets.setdefault(int(post[i]), i)
    selected = np.array(sorted(targets.values()), dtype=np.int64)
    return (
        selected,
        [np.array(candidates[i], dtype=np.int64) for i in selected],
        dict(
            direction="added->EPG",
            family_edges=len(families),
            reciprocal_edges=len(reverse),
            eligible=len(candidates),
            selected=len(selected),
            retained_reverse=[reverse[i] for i in selected],
            candidate_counts=[len(candidates[i]) for i in selected],
            reciprocal_synapses=int(counts[list(reverse)].sum()) if reverse else 0,
            selected_synapses=int(counts[selected].sum()),
            source_types=[str(g.type_names[g.type_index[pre[i]]]) for i in selected],
            bodies=g.node_ids[np.stack([pre[selected], post[selected]], axis=1)].tolist(),
        ),
    )


def slot_controls(g, added, epg, absolute):
    selected, choices, meta = slots(g, added, epg)
    controls = []
    state = "matched"
    reason = None
    try:
        if not len(selected):
            raise NoMatch("no anatomical matches on registered side")
        totals = _totals(g, absolute, selected)
        prior = []
        for seed in CONTROL_SEEDS:
            cut = _assign(selected, choices, totals, seed, prior)
            stats = _balance(totals, selected, cut)
            if (
                not np.array_equal(g.post[cut], g.post[selected])
                or any(
                    not np.array_equal(x[g.pre[cut]], x[g.pre[selected]])
                    for x in (g.side, g.sign, g.type_index)
                )
                or any(set(cut) == set(prev) for prev in prior)
            ):
                raise ValueError("invalid cross-type control")
            control = dict(
                seed=seed,
                slots=cut.tolist(),
                balance=stats,
                bodies=g.node_ids[np.stack([g.pre[cut], g.post[cut]], axis=1)].tolist(),
            )
            controls.append(control)
            prior.append(cut)
    except NoMatch as exc:
        state, reason = "insufficient", str(exc)
    except RuntimeError as exc:
        if "inconclusive" not in str(exc):
            raise
        state, reason = "undetermined", str(exc)
    return dict(
        **meta,
        status=state,
        reason=reason,
        targets=selected.tolist(),
        controls=controls,
        missing=list(CONTROL_SEEDS[len(controls) :]),
    )


def build(p):
    g = p.graph
    if g.source_sha256 != B_SOURCE or g.n_nodes != 8894:
        raise ValueError("isolated B profile required")
    new = {name: cells(g, name) for name in ADDED}
    if {name: len(inds) for name, inds in new.items()} != ADDED:
        raise ValueError("wrong extension")
    added = np.sort(np.concatenate(list(new.values())))
    motor = p.readout.node_indices.cpu().numpy()
    if len(set(added)) != 102 or np.intersect1d(added, motor).size or g.input_mask[added].any():
        raise ValueError("invalid target population")
    groups = [matched_cells(g, added, s, motor) for s in CONTROL_SEEDS]
    if len(set(tuple(idx) for idx in groups)) != 3:
        raise ValueError("duplicate control populations")
    ctrl = [
        dict(seed=s, nodes=idx.tolist(), bodies=g.node_ids[idx].tolist())
        for s, idx in zip(CONTROL_SEEDS, groups, strict=True)
    ]
    return dict(
        nodes=added.tolist(),
        bodies=g.node_ids[added].tolist(),
        types=ADDED,
        cell_controls=ctrl,
        feedback=slot_controls(g, added, cells(g, "EPG"), absolute_weights(p)),
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "vectors", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    c = load_circuit(args.models, ROOT / "configs/v3/backbones.json", "VO2", 1, "cpu")
    card = restore_vectors(c, args.vectors)
    if card["step"] != 306 or c.policy.graph.source_sha256 != B_SOURCE:
        raise ValueError("only the completed B PPO endpoint is eligible")
    p = c.policy.eval().requires_grad_(False)
    result = build(p)
    if fingerprint(changes(p)) != card["dynamics"]:
        raise ValueError("parameters changed")
    result.update(
        dynamics=card["dynamics"],
        parent=c.parent_digest,
        graph=B_SOURCE,
        vectors=card["vectors"],
        card=file_sha256(args.vectors / "model_card.json"),
    )
    digest = write_new(args.out, result)
    print(digest, result["feedback"]["status"], len(result["feedback"]["controls"]))


if __name__ == "__main__":
    main()
