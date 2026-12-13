"""Checks against substituting a hybrid model, hidden fields or different DN grouping."""

import json

import pytest
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import FROZEN_VERSION, PLASTIC, SPEED, STEER
from flytrack_v3.portable import (
    ARCHITECTURE,
    SCHEMA,
    base_path,
    card_fields,
    expected,
    inspect,
    load_bundle,
)
from flytrack_v3.world import WORLD_VERSION


def miniature(folder, parent="VO2", step=1):
    names = expected(parent, 1)
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    card = dict(
        spec_version="v3",
        schema_version=SCHEMA,
        world_version=WORLD_VERSION,
        frozen_version=FROZEN_VERSION,
        architecture=ARCHITECTURE,
        variant=parent[:-1] + "3",
        turn={k: list(ids) for k, ids in STEER.items()},
        speed=list(SPEED),
        parameters=list(PLASTIC),
        frozen="placeholder",
        dynamics="placeholder",
        vectors=file_sha256(folder / "vectors.pt"),
        provenance=dict(
            parent_variant=parent,
            train_seed=1,
            parent=file_sha256(folder / base_path(parent, 1) / "SHA256SUMS"),
            step=step,
            revision="a" * 40,
            fit_card="b" * 64,
        ),
    )
    (folder / "model_card.json").write_text(json.dumps(card))
    (folder / "SHA256SUMS").write_text(
        "".join(f"{file_sha256(folder / name)}  {name}\n" for name in sorted(names))
    )
    return card


def test_only_the_three_vectors_and_named_dns_are_accepted(tmp_path):
    card = miniature(tmp_path)
    assert card_fields(card) == ("VO2", 1)
    for change in (
        {"turn": {}},
        {"speed": ["DNg100"]},
        {"parameters": [*PLASTIC, "controller"]},
        {"schema_version": 1},
        {"world_version": "legacy"},
        {"frozen_version": "legacy"},
        {"readout": "memory"},
        {"variant": "GRU3"},
        {"provenance": {**card["provenance"], "train_seed": True}},
    ):
        with pytest.raises(ValueError):
            card_fields({**card, **change})


def test_exploratory_bundle_is_not_authorized_for_ros(tmp_path):
    card = miniature(tmp_path)
    assert inspect(tmp_path) == card
    with pytest.raises(ValueError, match="registration"):
        load_bundle(tmp_path)
    (tmp_path / "vectors.pt").write_bytes(b"other")
    with pytest.raises(ValueError, match="checksum"):
        inspect(tmp_path)
    (tmp_path / "readout.pt").touch()
    with pytest.raises(ValueError, match="unexpected"):
        inspect(tmp_path)
    (tmp_path / "alias").symlink_to(tmp_path / "model_card.json")
    with pytest.raises(ValueError, match="links"):
        inspect(tmp_path)


def test_schema1_dispatch_stops_before_any_io(tmp_path):
    from flytrack_v3 import deployment

    with pytest.raises(RuntimeError, match="schema 1 is withdrawn"):
        deployment.export_bundle(None, None, tmp_path / "no-output")
    with pytest.raises(RuntimeError, match="schema 1 is withdrawn"):
        deployment.load_bundle(None)
    assert not list(tmp_path.iterdir())
