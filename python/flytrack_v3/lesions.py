"""Offline causal interventions. Never imported by the deployed circuit.

Slots are indexed in original MaleCNS edge order. A cut drops current without
renormalizing other edges. A swap retains the recipient's signed current weight.
Neuron silencing removes outgoing currents and suppresses any direct DN readout.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from flytrack_v2.model.csr import CSRLayout


def cells(graph, cell_type):
    idx = np.flatnonzero(graph.type_names[graph.type_index] == cell_type)
    if not len(idx):
        raise ValueError(f"no cells of type {cell_type}")
    return idx


def pathway(graph, pre, post):
    source = cells(graph, pre)
    target = cells(graph, post)
    result = np.flatnonzero(np.isin(graph.pre, source) & np.isin(graph.post, target))
    if not len(result):
        raise ValueError("pathway absent from sampled connectome")
    return result


def _ids(ids, size):
    ids = np.asarray(ids)
    if (
        ids.dtype.kind not in "iu"
        or ids.ndim != 1
        or not len(ids)
        or len(set(ids)) != len(ids)
        or ids.min() < 0
        or ids.max() >= size
    ):
        raise ValueError("malformed intervention indices")
    return ids.astype(np.int64)


def matched_cells(graph, targets, seed, motor):
    """Same side, sign, seed modality and motor status. Nearest log-degree profiles."""
    targets = _ids(targets, graph.n_nodes)
    available = np.ones(graph.n_nodes, dtype=bool)
    available[targets] = False
    motor_mask = np.isin(np.arange(graph.n_nodes), motor)
    features = np.log1p(
        np.stack(
            [
                np.bincount(ids, weights=weights, minlength=graph.n_nodes)
                for ids in (graph.pre, graph.post)
                for weights in (None, graph.synapse_count)
            ],
            axis=1,
        )
    )
    rng = np.random.default_rng(seed)
    chosen = []
    for i in rng.permutation(targets):
        candidate = np.flatnonzero(
            available
            & (graph.side == graph.side[i])
            & (graph.sign == graph.sign[i])
            & (graph.input_mask == graph.input_mask[i])
            & (motor_mask == motor_mask[i])
        )
        if not len(candidate):
            raise ValueError("no matched control neuron without replacement")
        distance = ((features[candidate] - features[i]) ** 2).sum(axis=1)
        j = rng.choice(candidate[np.argsort(distance, kind="stable")[:3]])
        available[j] = False
        chosen.append(j)
    return np.sort(chosen)


def matched_edges(graph, targets, seed):
    """Match post neuron, presynaptic sign and side. Prefer similar synapse counts."""
    targets = _ids(targets, graph.n_edges)
    available = np.ones(graph.n_edges, dtype=bool)
    available[targets] = False
    side = graph.side[graph.pre]
    sign = graph.sign[graph.pre]
    counts = graph.synapse_count
    rng = np.random.default_rng(seed)
    chosen = []
    for i in rng.permutation(targets):
        candidate = np.flatnonzero(
            available & (graph.post == graph.post[i]) & (side == side[i]) & (sign == sign[i])
        )
        if not len(candidate):
            raise ValueError("no matched control edges without replacement")
        distance = np.abs(np.log(counts[candidate] / counts[i]))
        j = rng.choice(candidate[np.argsort(distance, kind="stable")[:3]])
        available[j] = False
        chosen.append(j)
    return np.sort(chosen)


def feedback_sets(graph, cell_type, seeds):
    """Cut one arm of measured two-neuron cycles, conditional on local controls.

    At most one slot per recipient. For a given slot, controls terminate at
    that same neuron and have matching type, side, sign and synapse ratio
    within [0.8, 1.25]. They lack the direct return projection. Longer return
    paths may remain in either group. Do not cut both arms of the same cycle.
    """
    family = pathway(graph, cell_type, cell_type)
    pre, post, counts = graph.pre, graph.post, graph.synapse_count
    slots = {(int(pre[i]), int(post[i])): int(i) for i in family}
    if len(slots) != len(family):
        raise ValueError("duplicate intra-type connections")
    reverse = {i: slots[b, a] for (a, b), i in slots.items() if (b, a) in slots and a != b}

    def gap(a, b):
        x, y = int(counts[a]), int(counts[b])
        return Fraction(max(x, y), min(x, y))

    possible = {}
    for i in sorted(reverse):
        same_post = family[post[family] == post[i]]
        source = pre[same_post]
        strength = counts[same_post].astype(np.int64)
        keep = (
            (source != post[i])
            & (graph.side[source] == graph.side[pre[i]])
            & (graph.sign[source] == graph.sign[pre[i]])
            & (5 * strength >= 4 * int(counts[i]))
            & (4 * strength <= 5 * int(counts[i]))
        )
        candidates = [int(t) for t in same_post[keep] if t not in reverse]
        if candidates:
            # Compare ratios with exact integer cross-products, avoiding
            # platform-dependent rounding of equal log distances.
            possible[i] = sorted(candidates, key=lambda t: (gap(t, i), int(t)))[:3]
    chosen, used = [], set()

    def priority(k):
        difference = sum(gap(i, k) for i in possible[k])
        return -len(possible[k]), difference, -int(counts[k]), k

    for i in sorted(possible, key=priority):
        if int(post[i]) in used or reverse[i] in chosen:
            continue
        chosen.append(i)
        used.add(int(post[i]))
    if not chosen:
        raise ValueError("no anatomical match for a reciprocal projection")
    chosen = np.array(sorted(chosen))
    base = dict(
        type=cell_type,
        within_type_edges=len(family),
        reciprocal_edges=len(reverse),
        matchable=len(possible),
        selected=len(chosen),
        returns=[reverse[i] for i in chosen],
        return_synapses=[int(counts[reverse[i]]) for i in chosen],
        body_pairs=graph.node_ids[np.stack((pre[chosen], post[chosen]), axis=1)].tolist(),
        candidates=[len(possible[i]) for i in chosen],
    )
    result = {f"feedback/{cell_type}": dict(cut=chosen, loop={**base, "control": False})}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # Minimise aggregate synapse imbalance among 256 independent
        # draws per seed. Use only anatomy, never trajectories or rewards.
        draws = np.stack([rng.choice(possible[i], 256) for i in chosen], axis=1)
        imbalance = np.abs(counts[draws].sum(1) - counts[chosen].sum())
        matched = draws[imbalance.argmin()]
        if not np.array_equal(post[chosen], post[matched]) or set(matched) & set(reverse):
            raise ValueError("invalid feedback control")
        result[f"matched_feedback/{cell_type}/{seed}"] = dict(
            cut=matched,
            loop={
                **base,
                "control": True,
                "seed": seed,
                "ratios": (counts[matched] / counts[chosen]).tolist(),
                "matched_body_pairs": graph.node_ids[
                    np.stack((pre[matched], post[matched]), axis=1)
                ].tolist(),
            },
        )
    return result


def swapped_sources(graph, seed, passes=3, *, absolute=None):
    """Double-edge swaps with exact degree, side, sign and synapse conservation."""
    if not isinstance(passes, int) or passes < 0:
        raise ValueError("swap passes must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    pre, post = graph.pre.copy(), graph.post
    n = graph.n_nodes
    pairs = set((pre * n + post).tolist())
    if len(pairs) != len(pre):
        raise ValueError("duplicate original edge")
    labels = np.stack(
        (graph.sign[pre], graph.side[pre], graph.side[post], graph.synapse_count), axis=1
    )
    _, group = np.unique(labels, axis=0, return_inverse=True)
    # The permutation operates on the sorted *indices*. Default quicksort
    # can order equal counts differently on x86 and ARM.
    groups = np.split(np.argsort(group, kind="stable"), np.cumsum(np.bincount(group))[:-1])
    swaps = 0
    for _ in range(passes):
        for members in groups:
            order = rng.permutation(members)
            for i, j in zip(order[0::2], order[1::2], strict=False):
                a, b, c, d = int(pre[i]), int(post[i]), int(pre[j]), int(post[j])
                if a == c or b == d or a == d or c == b or c * n + b in pairs or a * n + d in pairs:
                    continue
                pairs.remove(a * n + b)
                pairs.remove(c * n + d)
                pairs.update((c * n + b, a * n + d))
                pre[i], pre[j] = c, a
                swaps += 1
    if (
        len(pairs) != graph.n_edges
        or np.any(pre == post)
        or not np.array_equal(graph.side[pre], graph.side[graph.pre])
        or not np.array_equal(graph.sign[pre], graph.sign[graph.pre])
        or not np.array_equal(np.bincount(pre, minlength=n), np.bincount(graph.pre, minlength=n))
        or not np.array_equal(
            np.bincount(pre, weights=graph.synapse_count, minlength=n),
            np.bincount(graph.pre, weights=graph.synapse_count, minlength=n),
        )
    ):
        raise ValueError("connectivity control violated graph invariants")
    retained = np.array([int(e) in pairs for e in (graph.pre * n + graph.post)])
    singleton = np.bincount(group)[group] == 1
    if absolute is not None:
        absolute = np.asarray(absolute, dtype=np.float64)
        if (
            absolute.shape != pre.shape
            or (absolute < 0).any()
            or not np.isfinite(absolute).all()
            or absolute.sum() <= 0
        ):
            raise ValueError("expected nonnegative finite edge magnitudes")

    def share(mask):
        counts = graph.synapse_count.astype(np.int64)
        return dict(
            edges=int(mask.sum()),
            edge_fraction=float(mask.mean()),
            synapses=int(counts[mask].sum()),
            synapse_fraction=float(counts[mask].sum() / counts.sum()),
            absolute_weight_fraction=(
                float(absolute[mask].sum() / absolute.sum()) if absolute is not None else None
            ),
        )

    return pre, dict(
        swaps=swaps,
        ordering="stable-original-slot-v1",
        changed_edges=graph.n_edges - int(retained.sum()),
        changed_slots=int((pre != graph.pre).sum()),
        singleton=share(singleton),
        unchanged_slots=share(pre == graph.pre),
        retained_connections=share(retained),
        all_slots=share(np.ones_like(retained)),
        passes=passes,
        seed=seed,
    )


def digest(array):
    return hashlib.sha256(np.asarray(array, dtype="<i8").tobytes()).hexdigest()


@dataclass
class Perturbation:
    """Frozen evaluation operator. No edits to policy parameters, graph, rest or state dict."""

    layout: CSRLayout
    matrix: torch.Tensor
    motor: torch.Tensor
    description: dict

    @classmethod
    @torch.no_grad()
    def create(cls, policy, *, silence=None, cut=None, swap=None, loop=None):
        if sum(x is not None for x in (silence, cut, swap)) > 1:
            raise ValueError("only one intervention per comparison")
        if loop is not None and cut is None:
            raise ValueError("feedback metadata requires a cut")
        graph = policy.graph
        core = policy.core
        layout = core.csr
        nodes = policy.readout.node_indices
        keep = torch.ones_like(nodes, dtype=torch.bool)
        weights = core.weight_values().clone()
        tag = dict(kind="sham")
        if silence is not None:
            idx = _ids(silence, graph.n_nodes)
            cut = np.flatnonzero(np.isin(graph.pre, idx))
            keep = ~torch.isin(nodes, torch.as_tensor(idx, device=nodes.device))
            tag = dict(
                kind="silence", cells=graph.node_ids[idx].tolist(), motor_cells=int((~keep).sum())
            )
        if cut is not None:
            if silence is None:
                cut = _ids(cut, graph.n_edges)
                tag = dict(kind="cut")
            slots = np.isin(layout.order, cut)
            if loop is not None:
                tag["loop"] = loop
                tag["removed_magnitude"] = float(
                    weights[torch.as_tensor(slots, device=weights.device)].abs().sum()
                )
            weights[torch.as_tensor(slots, device=weights.device)] = 0
            tag.update(
                slots=cut.tolist(),
                edges=len(cut),
                synapses=int(graph.synapse_count[cut].sum()),
                slots_sha256=digest(cut),
            )
        if swap is not None:
            original = weights.detach().abs().cpu().numpy()[np.argsort(core.csr.order)]
            source, stats = swapped_sources(graph, swap, absolute=original)
            if not stats["changed_edges"]:
                raise ValueError("no connections changed")
            layout = CSRLayout(source, graph.post, graph.n_nodes).to(weights.device)
            new_order = np.argsort(core.csr.order)[layout.order]
            weights = weights[torch.as_tensor(new_order, device=weights.device)]
            tag = dict(kind="rewire", source_sha256=digest(source), **stats)
        return cls(layout, layout.matrix(weights), keep, tag)

    @torch.no_grad()
    def advance(self, p, code, state):
        """Apply the same five membrane updates as the intact graph, using modified currents."""
        current = p.projection(p.input_norm(code, p.encoder.enabled))
        core = p.core
        exp = -core.neural_dt / core.time_constants()[core.node_type, None]
        decay, update = exp.exp(), -exp.expm1()
        drive = current.T.contiguous() + core.bias[core.node_type, None]
        voltage = state.T.contiguous()
        for _ in range(core.substeps):
            recurrent = torch.sparse.mm(self.matrix, core.rates(voltage))
            voltage = decay * voltage + update * (drive + recurrent)
        voltage = voltage.T.contiguous()
        rates = core.rates(voltage).index_select(1, p.readout.node_indices)
        rates = torch.where(self.motor, rates, 0.0)
        linear = p.readout(rates)
        return p._distribution(linear).mode(), voltage, rates
