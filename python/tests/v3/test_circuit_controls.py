"""Biological controls conserve parent anatomy except for the registered intervention."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flytrack_v3.deterministic import MatchedInference, multiply
from flytrack_v3.lesions import (
    Perturbation,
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
from scripts.v3.circuit_io import read, save_state, write_new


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
    assert t.tolist() == [0, 1] and matched_edges(g, t, 8).tolist() == [2, 3]
    with pytest.raises(ValueError, match="absent"):
        pathway(g, "M", "A")
    with pytest.raises(ValueError, match="no matched"):
        matched_edges(g, np.array([0, 2]), 8)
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
    out = feedback_sets(g, "A", [3901, 3902, 3903])
    assert len(out) == 4
    base = out["feedback/A"]
    assert len(base["cut"]) == 1
    edge = base["cut"][0]
    reverse = base["loop"]["returns"][0]
    assert edge != reverse
    assert g.pre[edge] == g.post[reverse] and g.post[edge] == g.pre[reverse]
    for seed in (3901, 3902, 3903):
        control = out[f"matched_feedback/A/{seed}"]["cut"][0]
        assert control not in (edge, reverse)
        assert g.post[edge] == g.post[control] and g.sign[g.pre[edge]] == g.sign[g.pre[control]]
    g.synapse_count[2:4] = 19
    with pytest.raises(ValueError, match="anatomical match"):
        feedback_sets(g, "A", [3901])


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
