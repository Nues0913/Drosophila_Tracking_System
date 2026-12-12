"""Local transfer checks, without using the network or any credentials."""

import hashlib
import zipfile

import pytest
from flytrack_v3.train import sha256

from scripts.v3.registry import Publisher, write_new
from scripts.v3.sync_results import published, safe_name, verify_archive


def test_only_closed_log_records_are_accepted():
    a = "a" * 64
    first = f"PUBLISHED fit-VO3-s1-stage1 {a} 12345"
    assert published(first) == {}
    assert published(first + "\n" + first + "\n") == {"fit-VO3-s1-stage1": (a, 12345)}
    with pytest.raises(ValueError):
        published(first + "\n" + first.replace(a, "b" * 64) + "\n")
    with pytest.raises(ValueError):
        published("PUBLISHED malformed\n")


def test_members_are_bounded_and_replacement_refused(tmp_path):
    store = Publisher(tmp_path / "origin", "f" * 64)
    folder = store.root / "fit/VO3/s1/stage1"
    write_new(folder / "progress.json", dict(step=2400))
    (folder / "sequences.pt").write_bytes(b"recording")
    source = store.publish(folder, "fit")
    sink = tmp_path / "independent"
    for unit in source["archives"]:
        verify_archive(store.out / unit["name"], unit, sink)
    path = sink / "fit/VO3/s1/stage1/progress.json"
    assert path.is_file() and not (path.parent / "sequences.pt").exists()
    path.write_text("unverified")
    unit = source["archives"][0]
    with pytest.raises(ValueError, match="existing result"):
        verify_archive(store.out / unit["name"], unit, sink)


def test_bad_members_or_inconsistent_archive_fail(tmp_path):
    for value in ("/test", "../../test", "./test", "test/../exit", "test\\bad"):
        with pytest.raises(ValueError):
            safe_name(value)
    data = tmp_path / "test.zip"
    with zipfile.ZipFile(data, "x") as z:
        z.writestr("row/a", b"good")
    spec = dict(
        size=data.stat().st_size,
        sha256=sha256(data),
        files={"row/a": hashlib.sha256(b"bad").hexdigest()},
    )
    with pytest.raises(ValueError, match="bad archive member"):
        verify_archive(data, spec, tmp_path)
    with pytest.raises(ValueError, match="extra"):
        verify_archive(data, dict(spec, files={}), tmp_path)
    assert not (tmp_path / "row/a").exists()


def test_batch_must_be_read_back_before_receipts_are_marked(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    from scripts.v3 import sync_results as sync

    root = tmp_path / "local"
    store = Publisher(root, "a" * 64)
    client = sync.Transfer.__new__(sync.Transfer)
    client.local = root
    client.receipts = store.out
    client.drive = str(tmp_path / "drive")
    client.digest = store.expected
    events = {}
    for name in ("A", "B"):
        folder = root / name
        write_new(folder / "row.json", {"name": name})
        item = store.publish(folder, "formal")
        receipt = store.out / (name + ".json")
        events[name] = (sha256(receipt), item["archives"][0]["size"])
    calls = []

    def mock(args, timeout):
        assert args[:2] == ["rclone", "copy"]
        source, dest = map(Path, args[2:4])
        dest.mkdir(parents=True, exist_ok=True)
        for src in source.iterdir():
            shutil.copyfile(src, dest / src.name)
        calls.append(args)
        if len(calls) == 2:
            (dest / "B.zip").write_bytes(b"changed")

    monkeypatch.setattr(sync, "command", mock)
    with pytest.raises(ValueError, match="archive readback"):
        client.sync_batch(events)
    assert not (root / "verified").exists()
    client.sync_batch(events)
    client.sync_batch(events)
    assert len(calls) == 4
    assert all(
        read_file.is_file() for read_file in [root / "verified/A.json", root / "verified/B.json"]
    )
