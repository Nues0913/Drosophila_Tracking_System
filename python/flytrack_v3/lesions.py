"""Offline causal interventions. Never imported by the deployed circuit.

Slots are indexed in original MaleCNS edge order. A cut drops current without
renormalizing other edges. A swap retains the recipient's signed current weight.
Silenced cells stay at their undriven potential. Their outgoing currents are
removed and any direct DN readout is fixed at its normalization mean.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from flytrack_v2.model.csr import CSRLayout

from .circuit import SPEED

# The existing local synapse ratio is [0.8, 1.25]. Also bound the relative
# mismatch of both totals against the treated arm, before observing outcomes.
BALANCE_TOLERANCE = 0.05


class NoMatch(ValueError):
    """The requested anatomical control is infeasible."""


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


def _roles(graph, motor):
    """0 non-DN, 1 steering only, 2 steering and speed, for the registered ten DNs."""
    roles = np.zeros(graph.n_nodes, dtype=np.int8)
    motor = np.asarray(motor, dtype=np.int64)
    roles[motor] = 1 + np.isin(graph.type_names[graph.type_index[motor]], SPEED)
    return roles


def matched_cells(graph, targets, seed, motor):
    """Match side, sign, seed modality and DN function, then log-degree profiles."""
    targets = _ids(targets, graph.n_nodes)
    available = np.ones(graph.n_nodes, dtype=bool)
    available[targets] = False
    roles = _roles(graph, motor)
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
            & (roles == roles[i])
        )
        if not len(candidate):
            raise NoMatch("no matched control neuron with the same side, sign, input and DN role")
        distance = ((features[candidate] - features[i]) ** 2).sum(axis=1)
        j = rng.choice(candidate[np.argsort(distance, kind="stable")[:3]])
        available[j] = False
        chosen.append(j)
    return np.sort(chosen)


@torch.no_grad()
def absolute_weights(policy):
    """Effective |W| including the policy's current gains, in original graph edge order."""
    return _original_magnitudes(policy.core.csr, policy.core.weight_values())


def _original_magnitudes(layout, weights):
    values = weights.abs().double().cpu().numpy()
    original = np.empty_like(values)
    original[layout.order] = values
    return original


def _totals(graph, absolute, targets):
    absolute = np.asarray(absolute, dtype=np.float64)
    if (
        absolute.shape != (graph.n_edges,)
        or not np.isfinite(absolute).all()
        or (absolute < 0).any()
        or absolute[targets].sum() <= 0
    ):
        raise ValueError("expected finite edge magnitudes and a nonzero target")
    return np.stack((graph.synapse_count, absolute))


def _balance(totals, targets, control):
    expected = totals[:, targets].sum(1)
    actual = totals[:, control].sum(1)
    error = np.abs(actual - expected) / expected
    if not np.isfinite(error).all() or (error > BALANCE_TOLERANCE + 1e-12).any():
        raise NoMatch("synapse count or effective absolute weight outside balance tolerance")
    return dict(
        tolerance=BALANCE_TOLERANCE,
        target_synapses=int(expected[0]),
        control_synapses=int(actual[0]),
        synapse_relative_error=float(error[0]),
        target_absolute_weight=float(expected[1]),
        control_absolute_weight=float(actual[1]),
        absolute_weight_relative_error=float(error[1]),
    )


def _assign(targets, choices, totals, seed, previous=()):
    """One binary variable per allowed pair. Exclude whole previously selected edge sets."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix, vstack

    n = len(targets)
    if any(not len(c) for c in choices):
        raise NoMatch("no matched edge for at least one target stratum")
    candidates = np.concatenate(choices)
    distinct, index = np.unique(candidates, return_inverse=True)
    if len(distinct) < n:
        raise NoMatch("no matched control edges without replacement")
    if len(distinct) == n and previous:
        raise NoMatch("no further distinct controls in the anatomical strata")
    rows = np.repeat(np.arange(n), [len(c) for c in choices])
    # Require one choice per target and at most one use of each candidate.
    incidence = coo_matrix(
        (np.ones(2 * len(rows)), (np.r_[rows, n + index], np.tile(np.arange(len(rows)), 2))),
        shape=(n + len(distinct), len(rows)),
    )
    ratios = totals[:, candidates] / totals[:, targets].sum(1, keepdims=True)
    excluded = [np.isin(candidates, ids)[None, :] for ids in previous]
    constraints = vstack([incidence, ratios, *excluded], format="csc")
    lo = np.r_[
        np.ones(n),
        np.zeros(len(distinct)),
        np.full(2, 1 - BALANCE_TOLERANCE),
        np.zeros(len(previous)),
    ]
    hi = np.r_[
        np.ones(n + len(distinct)), np.full(2, 1 + BALANCE_TOLERANCE), np.full(len(previous), n - 1)
    ]
    # Random costs choose among admissible solutions without using any behavioral result.
    result = milp(
        np.random.default_rng(seed).random(len(rows)),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(constraints, lo, hi),
        options={"time_limit": 5.0},
    )
    if result.status == 2:
        raise NoMatch("no distinct matched edge set meeting synapse and absolute weight tolerance")
    if not result.success:
        raise RuntimeError(f"edge matching inconclusive, feasibility unproven: {result.message}")
    selected = result.x > 0.5
    matched = candidates[selected]
    if (
        not np.array_equal(rows[selected], np.arange(n))
        or len(np.unique(matched)) != n
        or any(set(ids) == set(matched) for ids in previous)
    ):
        raise RuntimeError("invalid assignment returned by edge matcher")
    try:
        _balance(totals, targets, matched)
    except NoMatch as exc:
        raise RuntimeError("inexact solver result, feasibility unproven") from exc
    return matched


def matched_edges(graph, targets, seed, *, absolute):
    """Match recipient, source side/sign, synapse ratios and both removal budgets."""
    targets = _ids(targets, graph.n_edges)
    totals = _totals(graph, absolute, targets)
    available = np.ones(graph.n_edges, dtype=bool)
    available[targets] = False
    side = graph.side[graph.pre]
    sign = graph.sign[graph.pre]
    counts = graph.synapse_count
    choices = []
    for i in targets:
        candidate = np.flatnonzero(
            available & (graph.post == graph.post[i]) & (side == side[i]) & (sign == sign[i])
        )
        ratio = counts[candidate] / counts[i]
        choices.append(candidate[(ratio >= 0.8) & (ratio <= 1.25)])
    return np.sort(_assign(targets, choices, totals, seed))


def feedback_sets(graph, cell_type, seeds, *, absolute):
    """Cut one arm of measured two-neuron cycles, conditional on local controls.

    At most one slot per recipient. For a given slot, controls terminate at
    that same neuron and have matching type, side, sign and synapse ratio
    within [0.8, 1.25]. They lack the direct return projection. Longer return
    paths may remain in either group. Do not cut both arms of the same cycle.
    """
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct feedback control seeds")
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
            possible[i] = sorted(candidates, key=lambda t: (gap(t, i), int(t)))
    chosen, used = [], set()

    def priority(k):
        # Preserve the original treated arm, but allow all eligible control choices.
        nearest = possible[k][:3]
        difference = sum(gap(i, k) for i in nearest)
        return -len(nearest), difference, -int(counts[k]), k

    for i in sorted(possible, key=priority):
        if int(post[i]) in used or reverse[i] in chosen:
            continue
        chosen.append(i)
        used.add(int(post[i]))
    if not chosen:
        raise ValueError("no anatomical match for a reciprocal projection")
    chosen = np.array(sorted(chosen))
    totals = _totals(graph, absolute, chosen)
    controls = {}
    warning = None
    choices = [possible[i] for i in chosen]
    for seed in seeds:
        try:
            controls[seed] = _assign(chosen, choices, totals, seed, controls.values())
        except NoMatch as exc:
            warning = str(exc)
            break
    distinct = len({tuple(sorted(v)) for v in controls.values()})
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
        balance_tolerance=BALANCE_TOLERANCE,
        requested_controls=len(seeds),
        distinct_controls=distinct,
        repeated_controls=len(controls) - distinct,
        missing_controls=len(seeds) - distinct,
        selected_seeds=list(controls),
        missing_seeds=seeds[len(controls) :],
        warning=warning,
    )
    result = {f"feedback/{cell_type}": dict(cut=chosen, loop={**base, "control": False})}
    for seed, matched in controls.items():
        if not np.array_equal(post[chosen], post[matched]) or set(matched) & set(reverse):
            raise ValueError("invalid feedback control")
        result[f"matched_feedback/{cell_type}/{seed}"] = dict(
            cut=matched,
            matched_to=chosen,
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
    silenced_nodes: torch.Tensor | None = None

    @classmethod
    @torch.no_grad()
    def create(cls, policy, *, silence=None, cut=None, swap=None, loop=None, matched_to=None):
        if sum(x is not None for x in (silence, cut, swap)) > 1:
            raise ValueError("only one intervention per comparison")
        if (loop is not None or matched_to is not None) and cut is None:
            raise ValueError("feedback metadata requires a cut")
        graph = policy.graph
        core = policy.core
        layout = core.csr
        nodes = policy.readout.node_indices
        keep = torch.ones_like(nodes, dtype=torch.bool)
        weights = core.weight_values().clone()
        silenced = None
        tag = dict(kind="sham")
        if silence is not None:
            idx = _ids(silence, graph.n_nodes)
            cut = np.flatnonzero(np.isin(graph.pre, idx))
            silenced = torch.zeros(graph.n_nodes, dtype=torch.bool, device=nodes.device)
            silenced[torch.as_tensor(idx, device=nodes.device)] = True
            keep = ~silenced[nodes]
            motor_count = int((~keep).sum())
            if not len(cut) and not motor_count:
                raise ValueError("empty silence has neither outgoing edges nor a DN readout")
            roles = _roles(graph, nodes.cpu().numpy())[idx]
            tag = dict(
                kind="silence",
                cells=graph.node_ids[idx].tolist(),
                motor_cells=motor_count,
                speed_and_turn=int((roles == 2).sum()),
                turn_only=int((roles == 1).sum()),
                non_dn=int((roles == 0).sum()),
                voltage_baseline="core.bias[node_type]",
                dn_baseline="rate_mean",
            )
        if cut is not None:
            if silence is None:
                cut = _ids(cut, graph.n_edges)
                tag = dict(kind="cut")
            slots = torch.as_tensor(np.isin(layout.order, cut), device=weights.device)
            if loop is not None:
                tag["loop"] = loop
            if matched_to is not None:
                target = _ids(matched_to, graph.n_edges)
                if len(cut) != len(target) or np.intersect1d(target, cut).size:
                    raise ValueError("matched cuts require disjoint, equally sized arms")
                totals = _totals(graph, _original_magnitudes(layout, weights), target)
                tag["matched_to_sha256"] = digest(target)
                tag["balance"] = _balance(totals, target, cut)
            tag["removed_magnitude"] = float(weights[slots].double().abs().sum())
            weights[slots] = 0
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
        return cls(layout, layout.matrix(weights), keep, tag, silenced)

    @torch.no_grad()
    def advance(self, p, code, state):
        """Apply the same five membrane updates as the intact graph, using modified currents."""
        current = p.projection(p.input_norm(code, p.encoder.enabled))
        core = p.core
        exp = -core.neural_dt / core.time_constants()[core.node_type, None]
        decay, update = exp.exp(), -exp.expm1()
        bias = core.bias[core.node_type, None]
        drive = current.T.contiguous() + bias
        voltage = state.T.contiguous()
        silence = self.silenced_nodes
        if silence is not None:
            voltage = torch.where(silence[:, None], bias, voltage)
        for _ in range(core.substeps):
            recurrent = torch.sparse.mm(self.matrix, core.rates(voltage))
            voltage = decay * voltage + update * (drive + recurrent)
            if silence is not None:
                voltage = torch.where(silence[:, None], bias, voltage)
        voltage = voltage.T.contiguous()
        rates = core.rates(voltage).index_select(1, p.readout.node_indices)
        if silence is not None:
            rates = torch.where(self.motor, rates, p.readout.rate_mean)
        linear = p.readout(rates)
        return p._distribution(linear).mode(), voltage, rates
