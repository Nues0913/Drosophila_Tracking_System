"""Biological controls conserve parent anatomy except for the registered intervention."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.interfaces import ActionDistribution
from flytrack_v2.model import ConnectomeCoreV2, DNReadoutV2, GraphV2, ModelConfigV2
from flytrack_v2.model.csr import CSRLayout
from flytrack_v2.train.config import ROOT
from flytrack_v3.circuit import STEER
from flytrack_v3.deterministic import MatchedInference, multiply
from flytrack_v3.lesions import (
    BALANCE_TOLERANCE,
    NoMatch,
    Perturbation,
    absolute_weights,
    cells,
    feedback_sets,
    matched_cells,
    matched_edges,
    pathway,
    swapped_sources,
)
from flytrack_v3.ordered import OrderedInference, row_sum
from flytrack_v3.plasticity import Fit, imitation

from scripts.v3.circuit_data import target
from scripts.v3.circuit_intervene import ONSET, RELEASE, groups
from scripts.v3.circuit_io import read, save_state, write_new
from scripts.v3.circuit_probe import cases


def anatomy():
    return SimpleNamespace(
        n_nodes=10,
        n_edges=8,
        pre=np.array([0, 1, 2, 3, 4, 5, 6, 7]),
        post=np.array([8, 9, 8, 9, 8, 9, 8, 9]),
        node_ids=np.arange(100, 110),
        sign=np.array([1, 1, 1, 1, -1, -1, -1, -1, 1, 1]),
        side=np.zeros(10),
        input_mask=np.array([1] * 8 + [0, 0]),
        synapse_count=np.array([5, 5, 5, 5, 3, 3, 3, 3]),
        type_names=np.array(["A", "B", "C", "D", "M"]),
        type_index=np.repeat(np.arange(5), 2),
    )


def test_edge_and_cell_controls_are_disjoint_and_signed():
    g = anatomy()
    c = cells(g, "A")
    assert c.tolist() == [0, 1]
    assert matched_cells(g, c, 52, [8, 9]).tolist() == [2, 3]
    t = pathway(g, "A", "M")
    absolute = np.ones(g.n_edges)
    assert t.tolist() == [0, 1] and matched_edges(g, t, 8, absolute=absolute).tolist() == [2, 3]
    with pytest.raises(ValueError, match="absent"):
        pathway(g, "M", "A")
    with pytest.raises(ValueError, match="no matched"):
        matched_edges(g, np.array([0, 2]), 8, absolute=absolute)
    with pytest.raises(ValueError, match="one intervention"):
        Perturbation.create(None, silence=c, cut=t)


def test_shuffle_preserves_the_graph_constraints_and_original_slots():
    g = anatomy()
    source = g.pre.copy()
    sham, info = swapped_sources(g, 39, 0)
    np.testing.assert_array_equal(source, sham)
    assert info["changed_edges"] == 0
    trial, info = swapped_sources(g, 39, 1)
    assert info["changed_edges"] > 0
    np.testing.assert_array_equal(trial, swapped_sources(g, 39, 1)[0])
    np.testing.assert_array_equal(g.pre, source)
    np.testing.assert_array_equal(g.sign[source], g.sign[trial])
    assert sorted(trial) == sorted(source)
    assert len(set(zip(trial, g.post, strict=True))) == g.n_edges


def test_one_actor_sparse_reduction_preserves_empty_rows():
    matrix = torch.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [8.0, 3.0, 4.0]])
    csr = matrix.to_sparse_csr()
    rates = torch.tensor([[3.0, 2.0], [4.0, 4.0], [5.0, 1.0]])
    with pytest.raises(ValueError, match="inference"):
        row_sum(csr, rates)
    with torch.no_grad(), OrderedInference() as mode:
        for n in (1, 2):
            actual = torch.sparse.mm(csr, rates[:, :n])
            torch.testing.assert_close(actual, matrix @ rates[:, :n], atol=0, rtol=0)
        assert mode.calls == 2
        with pytest.raises(ValueError, match="inference"):
            torch.sparse.mm(csr, torch.ones(3, 3))
    with torch.no_grad(), OrderedInference(16) as mode:
        r = rates.repeat(1, 8)
        for sparse in (csr, matrix.to_sparse_coo()):
            actual = torch.sparse.mm(sparse, r)
            torch.testing.assert_close(actual, matrix @ r, atol=0, rtol=0)
        assert mode.calls == 2


def test_imitation_stops_at_first_contact_and_keeps_teacher_out_of_codes():
    batch = dict(
        kinematics=torch.tensor(
            [[[0.4, 0.0, 0.15, 0.2], [2.0, 0.0, 0.0, 0.2], [2.0, 0.0, 0.0, 0.2]]]
        ),
        teacher=torch.full((1, 3, 2), 0.25),
        live=torch.tensor([[True, True, False]]),
        occluded=torch.tensor([[True, True, True]]),
    )
    y, w = target(batch, risk=2.0)
    assert y[0, 0, 0] == 0 and y[0, 1, 0] == 0.5
    assert w.tolist() == [[3.5, 1.5, 0.0]]
    out = torch.ones_like(y, requires_grad=True)
    loss, *_ = imitation(out, y, y, w, Fit())
    loss.backward()
    assert out.grad[0, 0].count_nonzero() and not out.grad[0, -1].count_nonzero()
    assert torch.equal(target(batch, teacher="paper")[0], batch["teacher"])


def test_cuda_controls_reject_cpu_and_gradient_passes():
    with pytest.raises(ValueError, match="inference only"), MatchedInference():
        pass
    with torch.no_grad(), MatchedInference() as mode:
        a = torch.eye(4)
        with pytest.raises(ValueError, match="CUDA"):
            torch.sparse.mm(a.to_sparse_csr(), a)
        assert mode.calls == 1
        with pytest.raises(ValueError, match="CUDA"):
            multiply(a, a)


def test_circuit_evidence_is_never_overwritten(tmp_path):
    path = tmp_path / "cfg.json"
    write_new(path, {"a": 1})
    with pytest.raises(FileExistsError):
        write_new(path, {"a": 2})
    assert read(path) == {"a": 1}
    p = tmp_path / "checkpoint.pt"
    save_state(p, dict(step=1))
    with pytest.raises(FileExistsError):
        save_state(p, dict(step=2))
    assert torch.load(p, weights_only=True)["step"] == 1


def test_pace_teacher_keeps_visible_actions_and_all_steering():
    point = [0.4, 0.0, 0.15, 0.18]
    states = torch.tensor([[point, point, [2.0, 0.0, 0.0, 0.18], [2.0, 2.0, 0.0, 0.18]]])
    original = torch.tensor([[[0.24, -0.2]] * 4])
    data = dict(
        kinematics=states,
        original=original,
        live=torch.tensor([[True, True, True, False]]),
        occluded=torch.tensor([[False, True, True, True]]),
    )
    y, weight = target(data, gap=0.8, risk=2, teacher="pace")
    assert torch.equal(y[..., 1], original[..., 1])
    assert torch.equal(y[:, 0], original[:, 0])
    torch.testing.assert_close(y[0, :, 0], torch.tensor([0.24, 0.108, 0.32, 0.18]))
    assert weight.tolist() == [[1.0, 3.0, 1.0, 0.0]]
    assert original[0, 1, 0].item() == pytest.approx(0.24)


def test_same_type_reciprocal_cut_keeps_a_real_return_and_one_way_controls():
    g = anatomy()
    g.type_index.fill(0)
    g.pre = np.array([0, 1, 2, 3, 4, 5, 6, 7])
    g.post = np.array([1, 0, 1, 0, 8, 9, 8, 9])
    absolute = np.ones(g.n_edges)
    out = feedback_sets(g, "A", [3901, 3902, 3903], absolute=absolute)
    assert len(out) == 2
    base = out["feedback/A"]
    assert len(base["cut"]) == 1
    assert base["loop"]["distinct_controls"] == 1
    assert base["loop"]["repeated_controls"] == 0
    assert base["loop"]["missing_controls"] == 2
    assert base["loop"]["missing_seeds"] == [3902, 3903] and base["loop"]["warning"]
    edge = base["cut"][0]
    reverse = base["loop"]["returns"][0]
    assert edge != reverse
    assert g.pre[edge] == g.post[reverse] and g.post[edge] == g.pre[reverse]
    control = out["matched_feedback/A/3901"]["cut"][0]
    assert control not in (edge, reverse)
    assert g.post[edge] == g.post[control] and g.sign[g.pre[edge]] == g.sign[g.pre[control]]
    g.synapse_count[2:4] = 19
    with pytest.raises(ValueError, match="anatomical match"):
        feedback_sets(g, "A", [3901], absolute=absolute)


def test_feedback_draws_unique_balanced_sets_and_exposes_missing_arms():
    g = anatomy()
    g.type_index.fill(0)
    g.sign.fill(1)
    g.post = np.array([1, 0, 1, 1, 1, 1, 1, 1])
    g.synapse_count.fill(20)
    # Three balanced choices, including one beyond the old nearest-three cap.
    absolute = np.array([1, 1, 1, 1, 2, 2, 2, 1.04])
    seeds = [3901, 3902, 3903]
    out = feedback_sets(g, "A", seeds, absolute=absolute)
    loop = out["feedback/A"]["loop"]
    assert loop["distinct_controls"] == 3 and loop["selected_seeds"] == seeds
    assert loop["repeated_controls"] == loop["missing_controls"] == 0
    assert loop["warning"] is None
    assert {int(out[f"matched_feedback/A/{s}"]["cut"][0]) for s in seeds} == {2, 3, 7}
    absolute[2:] = 2.0
    none = feedback_sets(g, "A", seeds, absolute=absolute)
    assert list(none) == ["feedback/A"]
    assert none["feedback/A"]["loop"]["missing_seeds"] == seeds
    assert none["feedback/A"]["loop"]["distinct_controls"] == 0


def test_real_epg_six_edges_have_one_control_and_dn_matching_respects_both_roles():
    graph = GraphV2.load(ROOT / "data/subgraphs/v2_cx_lat/graph.npz")
    core = ConnectomeCoreV2(graph, ModelConfigV2(), SensorContractV2())
    absolute = absolute_weights(SimpleNamespace(core=core))
    seeds = [3901, 3902, 3903]
    out = feedback_sets(graph, "EPG", seeds, absolute=absolute)
    arm = out["feedback/EPG"]
    assert len(arm["cut"]) == 6 and arm["loop"]["candidates"] == [1] * 6
    assert arm["loop"]["distinct_controls"] == 1 and arm["loop"]["missing_controls"] == 2
    control = out["matched_feedback/EPG/3901"]["cut"]
    assert graph.synapse_count[arm["cut"]].sum() == graph.synapse_count[control].sum() == 83
    assert absolute[control].sum() == pytest.approx(absolute[arm["cut"]].sum(), rel=0.05)
    dn = np.flatnonzero(np.isin(graph.node_ids, np.array(list(STEER.values()))))
    for seed in seeds:
        chosen = matched_cells(graph, cells(graph, "DNb05"), seed, dn)
        np.testing.assert_array_equal(chosen, cells(graph, "DNp09"))
        turn = matched_cells(graph, cells(graph, "DNa01"), seed, dn)
        assert set(turn) <= set(dn)
        assert not (set(turn) & set(np.r_[cells(graph, "DNb05"), cells(graph, "DNp09")]))
        assert not (set(matched_cells(graph, cells(graph, "PFL3"), seed, dn)) & set(dn))
    with pytest.raises(NoMatch, match="DN role"):
        matched_cells(graph, cells(graph, "DNb05"), 1, np.setdiff1d(dn, cells(graph, "DNp09")))
    p = SimpleNamespace(
        graph=graph, core=core, readout=SimpleNamespace(node_indices=torch.as_tensor(dn))
    )
    cfg = dict(cells=["DNb05"], pathways=[], graph_seeds=seeds)
    arms = [f"matched_silence/DNb05/{s}" for s in seeds]
    result = dict(cases(p, cfg, arms))
    assert "silence" in result[arms[0]]
    assert all(arms[0] in result[k]["unavailable"] for k in arms[1:])


def little_policy():
    """Two steering DNs with incoming edges and no outgoing edges."""
    graph = anatomy()
    graph.side = np.tile([-1, 1], 5)
    graph.group_mask = np.zeros(graph.n_nodes, dtype=np.int64)
    graph.pre[7] = 6  # Leave node 7 with no outgoing edge and no readout.
    csr = CSRLayout(graph.pre, graph.post, graph.n_nodes)
    weights = torch.tensor([1.0] * 4 + [-1.0] * 4)
    core = SimpleNamespace(
        csr=csr,
        weight_values=lambda: weights[csr.order],
        bias=torch.tensor([0.0, 0.25]),
        node_type=torch.tensor([0] * 8 + [1, 1]),
        time_constants=lambda: torch.ones(2),
        rates=lambda x: x,
        neural_dt=0.01,
        substeps=5,
    )
    config = ModelConfigV2(steer_types=("M",), speed_types=())
    readout = DNReadoutV2(graph, config, SensorContractV2()).requires_grad_(False)
    readout.rate_mean.copy_(torch.tensor([0.5, 0.25]))
    readout.rate_scale.fill_(0.25)
    return SimpleNamespace(
        graph=graph,
        core=core,
        readout=readout,
        encoder=SimpleNamespace(enabled=True),
        input_norm=lambda code, enabled: code,
        projection=lambda code: code,
        _distribution=lambda mean: ActionDistribution(mean, torch.zeros(2), 0.5, 1.5),
    ), weights


def test_silence_pins_every_substep_and_releases_without_integrated_drive():
    p, _ = little_policy()
    full = Perturbation.create(p)
    silent = Perturbation.create(p, silence=[8])
    assert silent.silenced_nodes.nonzero().flatten().tolist() == [8]
    assert silent.description["turn_only"] == 1 and silent.description["edges"] == 0
    state = p.core.bias[p.core.node_type][None].clone()
    state[0, 8] = 123.0
    drive = torch.zeros_like(state)
    drive[0, 8] = 10.0
    observed = []

    def inspect(voltage):
        if voltage.shape == (10, 1):
            observed.append(voltage[8, 0].item())
        return voltage

    p.core.rates = inspect
    assert (ONSET, RELEASE) == (160, 760)
    for _ in range(ONSET, RELEASE):
        command, state, rates = silent.advance(p, drive, state)
    assert observed == [0.25] * (600 * p.core.substeps)
    assert state[0, 8] == 0.25
    assert torch.equal(rates[0], p.readout.rate_mean)
    assert command[0, 1] == 0  # No turn bias from a single silenced DN.
    undriven = full.advance(p, torch.zeros_like(drive), state)[1]
    driven = full.advance(p, drive, state)[1]
    assert undriven[0, 8].item() == pytest.approx(0.25)
    assert driven[0, 8].item() == pytest.approx(0.25 + 10 * (1 - np.exp(-0.05)))
    with pytest.raises(ValueError, match="empty silence"):
        Perturbation.create(p, silence=[7])


def test_cut_budgets_use_current_csr_weights_and_fail_closed_after_change():
    p, weights = little_policy()
    target = np.array([0, 1])
    p.graph.synapse_count[:2] = 20
    p.graph.synapse_count[2:4] = 21
    weights[2:4] = 1.05
    absolute = absolute_weights(p)
    np.testing.assert_array_equal(absolute, weights.abs().numpy())
    matched = matched_edges(p.graph, target, 8, absolute=absolute)
    op = Perturbation.create(p, cut=matched, matched_to=target)
    stats = op.description["balance"]
    assert stats["tolerance"] == BALANCE_TOLERANCE == 0.05
    assert stats["synapse_relative_error"] == pytest.approx(0.05)
    assert stats["absolute_weight_relative_error"] == pytest.approx(0.05)
    assert stats["control_absolute_weight"] == op.description["removed_magnitude"]
    weights[2:4] = 0.5
    with pytest.raises(NoMatch, match="absolute weight"):
        Perturbation.create(p, cut=matched, matched_to=target)
    cfg = dict(cells=[], pathways=[["A", "M"]], graph_seeds=[3901])
    key = "matched_cut/A-M/3901"
    assert "unavailable" in dict(cases(p, cfg, [key]))[key]
    with pytest.raises(ValueError, match="unavailable control"):
        groups(p, {"interventions": cfg}, [key])
    weights[2:4] = 1
    p.graph.synapse_count[2:4] = 22
    with pytest.raises(NoMatch, match="synapse"):
        matched_edges(p.graph, target, 8, absolute=absolute_weights(p))


def test_solver_timeout_does_not_count_as_anatomical_absence(monkeypatch):
    from scipy import optimize

    def timeout(*args, **kwargs):
        assert 0 < kwargs["options"]["time_limit"] <= 5
        return SimpleNamespace(status=1, success=False, message="timeout")

    monkeypatch.setattr(optimize, "milp", timeout)
    with pytest.raises(RuntimeError, match="feasibility unproven"):
        matched_edges(anatomy(), [0, 1], 8, absolute=np.ones(8))


def test_strong_singleton_edges_are_accounted_for_in_count_and_weight_space():
    g = anatomy()
    g.synapse_count[0] = 1000
    strengths = np.array([10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    src, stat = swapped_sources(g, 3901, absolute=strengths)
    assert stat["singleton"]["edges"] == 1
    assert stat["singleton"]["synapses"] == 1000
    assert stat["singleton"]["absolute_weight_fraction"] == pytest.approx(10 / 17)
    assert stat["unchanged_slots"]["synapse_fraction"] == pytest.approx(
        g.synapse_count[g.pre == src].sum() / g.synapse_count.sum()
    )
    assert stat["retained_connections"]["edges"] >= stat["unchanged_slots"]["edges"]
    assert (
        swapped_sources(g, 1, 0, absolute=strengths)[1]["unchanged_slots"][
            "absolute_weight_fraction"
        ]
        == 1
    )
    with pytest.raises(ValueError, match="magnitudes"):
        swapped_sources(g, 1, absolute=-strengths)


def test_saved_sources_reproduce_weighted_retention_and_reject_damaged_topology():
    from scripts.v3.circuit_topology import retention

    g = anatomy()
    weights = np.linspace(1.0, 4.0, g.n_edges)
    src, details = swapped_sources(g, 3903, absolute=weights)
    report = retention(g, src, weights)
    for name, value in report.items():
        assert details[name] == value
    with pytest.raises(ValueError, match="non-conserving"):
        retention(g, np.zeros_like(src), weights)
