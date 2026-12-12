"""The policy dispatcher must reject the previous external-memory artifact."""

import json

import pytest
from flytrack_policy.artifact import artifact_spec, load_deployment_policy


def test_only_circuit_architecture_can_reach_v3_runtime(tmp_path):
    path = tmp_path / "model_card.json"
    card = {"spec_version": "v3", "schema_version": 2, "architecture": "MaleCNS-ten-DN"}
    path.write_text(json.dumps(card))
    assert artifact_spec(tmp_path) == "v3"
    for override in (
        {"schema_version": 1, "readout": "memory"},
        {"schema_version": 1},
        {"architecture": "memory"},
        {"architecture": None},
    ):
        path.write_text(json.dumps({**card, **override}))
        with pytest.raises(ValueError, match="circuit-only"):
            load_deployment_policy(tmp_path)
