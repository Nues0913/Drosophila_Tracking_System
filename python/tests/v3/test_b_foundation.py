"""Registration of one private foundation cannot replace graph A or initialize from A."""

import ast
from pathlib import Path

import pytest
from flytrack_v2.train.config import plan_rounds
from flytrack_v3 import circuit

from scripts.v3.b_foundation import (
    B_FILE,
    B_INVENTORY,
    B_SOURCE,
    FoundationCollector,
    private_root,
    settings,
)
from scripts.v3.b_register import source_profile


def test_parent_budget_and_no_controlled_perturbations():
    cfg, post = settings()
    rounds = plan_rounds(cfg)
    assert sum(x.updates for x in rounds) == 736
    assert sum(x.ticks for x in rounds) * 4 * cfg["envs_per_instance"] == 3002368
    assert cfg["model"]["graph_path"] == B_FILE
    assert cfg["model"]["speed_types"] == ["DNp09", "DNb05"]
    assert post["updates"] * post["rollout_steps"] * post["rows"] == 10027008
    assert post["occlusion_speed"]["coef"] == 0.02
    assert not {"exploration", "approach_cost", "applied_ratio"} & post.keys()


def test_original_checkout_cannot_train_or_register_b():
    with pytest.raises(ValueError, match="isolated"):
        private_root()
    with pytest.raises(ValueError, match="legacy"):
        FoundationCollector.__new__(FoundationCollector).restore({"world_version": "old"})


def test_private_registration_changes_only_explicit_graph_fields():
    src = Path(circuit.__file__)
    template = src.read_text()
    isolated = source_profile(template, "b" * 64)
    ast.parse(isolated)
    assert B_SOURCE in isolated and B_INVENTORY in isolated
    assert (
        isolated.replace("b" * 64, circuit.BACKBONES)
        .replace(B_SOURCE, circuit.GRAPH)
        .replace(B_INVENTORY, circuit.ORIGIN)
        .replace("(8894, 190347)", "(8792, 185261)")
        == template
    )
    assert src.read_text() == template
    for bad in [circuit.BACKBONES, "", B_SOURCE, "not a fingerprint"]:
        with pytest.raises(ValueError):
            source_profile(template, bad)
    with pytest.raises(ValueError):
        source_profile(isolated, "c" * 64)
    with pytest.raises(ValueError):
        source_profile(template + circuit.GRAPH, "c" * 64)
