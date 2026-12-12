import json
from zipfile import ZipFile

import pytest
from flytrack_v3.train import sha256

from scripts.v3.registry import Publisher, artifact, read, write_new
from scripts.v3.study import fetch_training


def test_receipt_cannot_be_reused_for_another_protocol(tmp_path):
    store = Publisher(tmp_path, "a" * 64)
    folder = tmp_path / "fit/VO3/s1/stage1"
    assert not store.check(folder)
    write_new(folder / "progress.json", dict(step=2400))
    with pytest.raises(ValueError, match="incomplete output"):
        store.check(folder)
    (folder / "sequences.pt").write_bytes(b"trajectory")
    receipt = store.publish(folder, "fit", dict(step=2400))
    assert store.check(folder)
    path = tmp_path / "receipts/fit-VO3-s1-stage1.json"
    assert receipt == read(path) and len(receipt["archives"]) == 2
    for unit in receipt["archives"]:
        archive = path.parent / unit["name"]
        assert sha256(archive) == unit["sha256"]
        with ZipFile(archive) as z:
            assert set(z.namelist()) == set(unit["files"])
            assert all(z.read(name) == (tmp_path / name).read_bytes() for name in z.namelist())
    with pytest.raises(FileExistsError):
        store.publish(folder, "fit")
    with pytest.raises(FileExistsError):
        write_new(path, dict(step=1))
    with pytest.raises(ValueError, match="different experiment"):
        Publisher(tmp_path, "b" * 64).check(folder)
    (folder / "sequences.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="changed result"):
        store.check(folder)


def test_artifact_requires_corresponding_backbone(tmp_path):
    cfg = dict(train_seeds=[1, 5], variants=["VO3"], reference_v1={5: 0})
    parent = tmp_path / "VO2/seed_1/stage2/final"
    legacy = tmp_path / "VO-late/seed_0/actor"
    parent.mkdir(parents=True)
    legacy.mkdir(parents=True)
    (parent / "SHA256SUMS").write_text("example")
    (legacy / "weights.pt").write_bytes(b"legacy")
    registry = {
        "VO2": {"1": sha256(parent / "SHA256SUMS")},
        "VO-late": {"0": {"weights.pt": sha256(legacy / "weights.pt")}},
    }
    for variant in ["VO3", "VO2"]:
        assert artifact(tmp_path, tmp_path, cfg, registry, variant, 1) == parent
    assert artifact(tmp_path, tmp_path, cfg, registry, "VO-late", 5) == legacy
    (legacy / "weights.pt").write_bytes(b"wrong")
    (parent / "SHA256SUMS").write_text("different")
    for variant, seed in [("VO3", 1), ("VO-late", 5), ("VO2", 8)]:
        with pytest.raises(ValueError):
            artifact(tmp_path, tmp_path, cfg, registry, variant, seed)


def test_fit_budget_uses_matched_seeds():
    cfg = dict(
        train_seeds=[1, 2],
        training=dict(
            seed_base=4000, stages=[{"steps": 1}, {"steps": 2}], optimizer=dict(mode="all")
        ),
    )
    saved = json.dumps(cfg)
    for stage in [1, 2]:
        recipe, opts = fetch_training(cfg, 2, stage)
        assert recipe["steps"] == stage and opts == dict(seed=4002, mode="all", device="cuda")
    assert saved == json.dumps(cfg)
    with pytest.raises(ValueError):
        fetch_training(cfg, 1, 0)
