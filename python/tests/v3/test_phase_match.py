"""Lock the directed side, the exact local controls and genuinely distinct global matches."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.v3 import phase_match as pm


def small_graph():
    # 4 added cells send to EPG node 4. Only slot 0 has a direct return.
    return SimpleNamespace(
        pre=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        post=np.array([4, 4, 4, 4, 0, 4, 4, 4, 4, 4]),
        sign=np.array([1, 1, 1, 1, 1, -1, 1, 1, 1, 1]),
        side=np.array([1, 1, 1, 1, 1, 1, -1, 1, 1, 1]),
        type_index=np.array([0, 0, 0, 0, 2, 0, 0, 1, 0, 0]),
        type_names=np.array(["test", "excluded", "EPG"]),
        synapse_count=np.array([100, 95, 100, 105, 140, 100, 100, 100, 79, 126]),
        n_edges=10,
        node_ids=np.arange(10) + 100,
    )


def check(g, weights):
    return pm.slot_controls(
        g, np.array([0, 1, 2, 3, 5, 6, 7, 8, 9]), np.array([4]), np.asarray(weights)
    )


def test_added_to_epg_only_and_exact_controls():
    g = small_graph()
    q = check(g, g.synapse_count)
    assert q["targets"] == [0] and q["retained_reverse"] == [4]
    assert q["candidate_counts"] == [3] and q["bodies"] == [[100, 104]]
    assert q["status"] == "matched" and not q["missing"]
    assert sorted(k["slots"][0] for k in q["controls"]) == [1, 2, 3]
    assert [k["seed"] for k in q["controls"]] == [3901, 3902, 3903]
    assert check(g, g.synapse_count) == q


def test_must_meet_both_budgets():
    g = small_graph()
    weights = np.ones(10)
    weights[1] = 1.06
    q = check(g, weights)
    assert q["status"] == "insufficient" and q["missing"] == [3903]
    g.synapse_count[2] = 106
    assert len(check(g, weights)["controls"]) == 1


def test_solver_timeout_is_not_infeasibility(monkeypatch):
    def timeout(*args, **kwargs):
        raise RuntimeError("inconclusive")

    monkeypatch.setattr(pm, "_assign", timeout)
    q = check(small_graph(), np.ones(10))
    assert q["status"] == "undetermined" and len(q["missing"]) == 3


def test_ineligible_nonreciprocal_and_duplicate_slots():
    g = small_graph()
    g.post[4] = 4
    assert check(g, np.ones(10))["status"] == "insufficient"
    g = small_graph()
    g.pre[1] = 0
    with pytest.raises(ValueError, match="duplicate"):
        check(g, np.ones(10))
