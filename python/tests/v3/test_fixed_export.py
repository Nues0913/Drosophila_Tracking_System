"""The registered fixed export is explicit and binds each control to its own matched main."""

from types import SimpleNamespace

import pytest

from scripts.v3 import circuit_export as exporter
from scripts.v3 import fixed_train


def circuit(variant):
    p = SimpleNamespace(variant=variant, config=SimpleNamespace(init_seed=2))
    return SimpleNamespace(policy=p, initial_frozen="f", parent_digest="p")


def record(variant):
    return dict(
        identity=dict(variant=variant, seed=2, parent="p", config={"wave2": {"arm": "conflict"}}),
        dynamics="trained",
        vectors="v",
        checkpoint="c",
    )


@pytest.mark.parametrize("variant", ["V2", "O2", "ER2", "GRU2", "RW2"])
def test_cannot_claim_conflict_export_without_a_registered_main(variant):
    with pytest.raises(ValueError):
        exporter.fixed_verified(circuit(variant), record(variant), None, None)


@pytest.mark.parametrize("arm", ["bias", "brake", "kl60", None])
def test_other_training_modes_keep_no_conflict_export(arm):
    info = record("VO2")
    info["identity"]["config"]["wave2"]["arm"] = arm
    with pytest.raises(ValueError):
        exporter.fixed_verified(circuit("VO2"), info, None, None)


def test_full_endpoint_and_references_must_bind(monkeypatch, tmp_path):
    primary = record("VO2")
    info = record("V2")
    (tmp_path / "model_card.json").write_text("registered")
    monkeypatch.setattr(exporter, "check_training_endpoint", lambda r: None)
    calls = []

    def validate(folder, models, variant, seed, step):
        calls.append((variant, seed, step))
        return primary if variant == "VO2" else info

    monkeypatch.setattr(fixed_train, "audit_ppo", validate)
    monkeypatch.setattr(exporter, "fingerprint", lambda c: "trained")
    monkeypatch.setattr(exporter, "changes", lambda p: {})
    monkeypatch.setattr(exporter, "frozen_fingerprint", lambda p: "f")
    actor = circuit("V2")
    with pytest.raises(ValueError, match="wrong matched"):
        exporter.fixed_verified(actor, info, None, tmp_path, tmp_path)
    info["identity"]["matched_main"] = dict(
        vectors="v", checkpoint="c", model_card=exporter.file_sha256(tmp_path / "model_card.json")
    )
    exporter.fixed_verified(actor, info, None, tmp_path, tmp_path)
    assert calls == [("V2", 2, 306), ("VO2", 2, 306)] * 2
    actor.initial_frozen = "changed"
    with pytest.raises(ValueError, match="differs"):
        exporter.fixed_verified(actor, info, None, tmp_path, tmp_path)
    primary["vectors"] = "wrong"
    with pytest.raises(ValueError, match="wrong matched"):
        exporter.fixed_verified(actor, info, None, tmp_path, tmp_path)
