"""Damage, omissions and cross-run substitutions must prevent reuse."""

from pathlib import Path

import pytest
from flytrack_v3.train import sha256

from python.tests.v3.r1_audit import r1_record
from scripts.v3.evaluate import CONFIG
from scripts.v3.provenance import Evidence, checkpoint_path, locate, publications
from scripts.v3.recovery import build, chunks, pending_fits, rehydrate, restore_plan
from scripts.v3.registry import BACKBONES, Publisher, read, write_new
from scripts.v3.restore_study import catalogue, publish, required_units, restore


def example(tmp_path, capsys, name="selection/VO3/s1/wind-curved"):
    store = Publisher(tmp_path / "study", sha256(CONFIG))
    folder = store.root / name
    write_new(folder / "manifest.json", dict(test=True))
    store.publish(folder, name.split("/")[0])
    jobs = store.root / "jobs"
    jobs.mkdir()
    (jobs / "first.log").write_text(capsys.readouterr().out)
    key = store.key(folder)
    marker = store.out / (key + ".json")
    receipt = read(marker)
    write_new(
        store.root / "verified" / marker.name,
        dict(
            receipt=sha256(marker),
            protocol=store.expected,
            stored={"receipts/" + u["name"]: u["sha256"] for u in receipt["archives"]},
        ),
    )
    return store, folder, key


@pytest.fixture
def historical_index(monkeypatch):
    """Exercise synthetic archive recovery without making the R1 actor executable."""

    def index(cfg):
        assert sha256(BACKBONES) == cfg["source"]["backbones_sha256"]
        return read(BACKBONES)

    def receipt_fixture(expected):
        assert expected == sha256(CONFIG)
        return r1_record(), {}

    monkeypatch.setattr("scripts.v3.provenance.protocol_files", receipt_fixture)
    monkeypatch.setattr("scripts.v3.provenance.verify_sources", index)


def test_recovery_reconstructs_published_units_once(tmp_path, capsys, historical_index):
    store, folder, key = example(tmp_path, capsys)
    db = Evidence(store.root, store.expected)
    plan = restore_plan(db)
    assert plan["units"] == {key: False}
    assert plan["remaining"] == db.cfg["variants"]
    assert db.complete().keys() == {key}
    bundle = tmp_path / "payload.zip"
    members = build(db, plan, bundle, tmp_path)
    parts = chunks(bundle, tmp_path, "dry", size=27)
    assert len(parts) > 1
    target = tmp_path / "restored"
    with pytest.raises(ValueError, match="damaged"):
        rehydrate(tmp_path, "restored", parts, "0" * 64, members)
    assert not target.exists()
    wrong = dict(members, **{next(iter(members)): "1" * 64})
    with pytest.raises(ValueError, match="incorrect result"):
        rehydrate(tmp_path, "restored", parts, sha256(bundle), wrong)
    assert not target.exists()
    rehydrate(tmp_path, "restored", parts, sha256(bundle), members)
    assert Publisher(target, store.expected).check(target / folder.relative_to(store.root))
    with pytest.raises(FileExistsError):
        rehydrate(tmp_path, "restored", parts, sha256(bundle), members)
    (tmp_path / next(iter(parts))).write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="upload mismatch"):
        rehydrate(tmp_path, "alternate", parts, sha256(bundle), members)
    assert not (tmp_path / "alternate").exists()


def test_compact_plan_preserves_unfinished_training_data_and_model_order():
    units = {
        "fit-VO3-s1-stage1": True,
        "fit-VO3-s1-stage2": True,
        "fit-VO3-s2-stage1": True,
        "selection-VO3-s1-wind-curved": False,
    }
    plan = dict(units=units, remaining=["VO3", "O3"], checkpoints={"c": "digest"})
    restored = pending_fits(plan, [1, 2, 3])
    assert restored["todo"] == {"VO3": [2, 3], "O3": [1, 2, 3]}
    assert restored["checkpoints"] == plan["checkpoints"]
    assert [k for k, big in restored["units"].items() if big] == ["fit-VO3-s2-stage1"]
    assert units["fit-VO3-s1-stage1"]
    with pytest.raises(ValueError, match="first-stage trajectories"):
        pending_fits(dict(plan, units={"fit-VO3-s1-stage1": False}), [1])
    with pytest.raises(ValueError, match="first-stage head"):
        pending_fits(dict(plan, units={"fit-VO3-s1-stage2": True}), [1])
    assert pending_fits(dict(plan, remaining=[]), [1])["todo"] == {}


def test_unsealed_results_and_undeclared_files(tmp_path, capsys, historical_index):
    store, folder, key = example(tmp_path, capsys, "formal/VO3/s1/wind-curved")
    db = Evidence(store.root, store.expected)
    with pytest.raises(ValueError, match="formal data"):
        restore_plan(db)
    with pytest.raises(ValueError, match="unaccounted"):
        db.complete()
    with pytest.raises(ValueError, match="absent from receipt"):
        db.require(folder.relative_to(store.root), "episodes.jsonl")
    (store.out / "duplicate.json").write_text("{}")
    with pytest.raises(ValueError, match="missing or extra"):
        db.complete()
    (folder / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="unpacked"):
        Evidence(store.root, store.expected).check(key)
    (store.root / "verified" / f"{key}.json").write_text('{"receipt": "other"}')
    with pytest.raises(ValueError, match="receipt"):
        Evidence(store.root, store.expected).check(key)


def test_cross_job_conflict_and_invalid_checkpoint_identity(tmp_path, capsys):
    store, folder, key = example(tmp_path, capsys)
    path = store.root / "jobs/second.log"
    path.write_text(f"PUBLISHED {key} {'f' * 64} 1\n")
    with pytest.raises(ValueError, match="conflicting publication"):
        publications(store.root)
    with pytest.raises(ValueError, match="wrong destination"):
        locate(key, "selection", "selection/VO3/s2/wind-curved/result")
    p = Path("fit/VO3/s1/stage2")
    progress = dict(variant="VO3", seed=1, stage=2, step=3840)
    assert checkpoint_path(p, progress) == str(p / "3840/checkpoint.pt")
    for bad in (dict(seed=3), dict(stage=1), dict(step=0), dict(variant="V3")):
        with pytest.raises(ValueError):
            checkpoint_path(p, dict(progress, **bad))


def test_restored_catalogue_pins_interrupted_logs_and_receipts(tmp_path, capsys, historical_index):
    store, folder, key = example(tmp_path / "input", capsys)
    expected = store.expected
    args = store.root.parent, "study", expected
    cfg = Evidence(store.root, expected).cfg
    keys = required_units(cfg)
    assert len(keys) == 60 + 120 + 6 + 2 + 145
    assert key in keys
    assert "formal-VO-late-s1-wind-curved" not in keys
    with pytest.raises(ValueError, match="incomplete formal"):
        catalogue(*args)
    table = catalogue(*args, complete=False)
    assert table["jobs"] == {"first.log": {"finished": False, "units": [key]}}
    index = tmp_path / "catalogue"
    digest = publish(table, index)
    pinned = index / "catalogue.json"
    receipt_name = f"study/receipts/{key}.json"
    assert receipt_name in (index / "files.txt").read_text().splitlines()
    dest = tmp_path / "restored"
    with pytest.raises(ValueError, match="catalogue digest"):
        restore(store.root.parent, dest, pinned, "0" * 64)
    assert not dest.exists()
    assert restore(store.root.parent, dest, pinned, digest) == 1
    assert catalogue(dest, "study", expected, complete=False) == table
    with pytest.raises(FileExistsError):
        restore(store.root.parent, dest, pinned, digest)
    (store.root.parent / receipt_name).write_text("{}")
    with pytest.raises(ValueError, match="differs from catalogue"):
        restore(store.root.parent, tmp_path / "bad", pinned, digest)
    assert not (tmp_path / "bad").exists()
