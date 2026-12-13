"""LC9 comparison must match synapse counts per edge, without assigning new signs."""

from collections import Counter
from types import SimpleNamespace

import numpy as np

from scripts.v3.circuit_io import ROOT
from scripts.v3.odor_lc9 import CONTROLS, matched_lc9


def test_maximal_exact_match_and_control_exclusion_on_original_graph():
    with np.load(ROOT / "data/subgraphs/v2_cx_lat/graph.npz") as z:
        g = SimpleNamespace(**dict(z))
    groups = matched_lc9(g)
    full = set(groups["full_cut"])
    assert len(full) == 73 and g.synapse_count[list(full)].sum() == 1760

    def counts(indices):
        return Counter(
            (g.post[j], g.side[g.pre[j]], g.sign[g.pre[j]], g.synapse_count[j]) for j in indices
        )

    matched = set()
    for seed in CONTROLS:
        x, y = groups[f"lc9_{seed}"], groups[f"control_{seed}"]
        assert len(x) == len(set(x)) == len(y) == len(set(y)) == 34
        assert set(x) <= full and not full.intersection(y)
        assert counts(x) == counts(y) and g.synapse_count[x].sum() == 737
        matched.add(tuple(y))
    assert len(matched) == len(CONTROLS)
