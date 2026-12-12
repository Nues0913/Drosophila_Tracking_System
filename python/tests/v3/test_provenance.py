"""Damage, omissions and cross-run substitutions must prevent reuse."""

from pathlib import Path

import pytest
from flytrack_v3.train import sha256

from scripts.v3.evaluate import CONFIG
from scripts.v3.provenance import Evidence, checkpoint_path, locate, publications
from scripts.v3.recovery import build, chunks, rehydrate, restore_plan
from scripts.v3.registry import Publisher, read, write_new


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


def test_recovery_reconstructs_published_units_once(tmp_path, capsys):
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


def test_unsealed_results_and_undeclared_files(tmp_path, capsys):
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
