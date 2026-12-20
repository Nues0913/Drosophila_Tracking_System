"""Offline checks for the V3 research release, with no dependency on retained runs."""

import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from scripts.v3 import verify_release as release

DOCS = Path(__file__).resolve().parents[3] / "docs" / "v3"


def pack_index(payload):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("endpoints.csv", payload)
    return zipfile.ZipFile(buf)


def test_public_endpoints_match_frozen_table():
    with pack_index((DOCS / "固定配方統計" / "endpoints.csv").read_bytes()) as z:
        rows = release.index(z)
    published = (DOCS / "archive" / "release-endpoints.csv").read_bytes()
    assert release.endpoint_csv(rows) == published
    assert b"flytrack:" not in published
    assert len(rows) == 25
    assert sum(int(row["archive_bytes"]) for row in rows.values()) == 7691004105
    assert [name for name, row in rows.items() if row["role"] == "main"] == [
        "conflict-306.zip",
        *(f"VO2-{i}-u306.zip" for i in range(2, 6)),
    ]


@pytest.mark.parametrize("change", ["duplicate", "missing", "wrong role", "partial"])
def test_index_rejects_incomplete_or_mislabeled_models(change):
    lines = (DOCS / "固定配方統計" / "endpoints.csv").read_bytes().splitlines()
    if change == "duplicate":
        lines[2] = lines[1]
    elif change == "missing":
        lines.pop()
    elif change == "wrong role":
        lines[1] = lines[1].replace(b",main,", b",control,")
    else:
        lines[1] = lines[1].replace(b",306,", b",288,")
    with pack_index(b"\n".join(lines)) as z, pytest.raises(ValueError):
        release.index(z)


@pytest.mark.parametrize("name", ["/abs", "../outside", "dir/./part", "a\\b", "C:/temp", "."])
def test_member_stays_below_archive_root(name):
    with pytest.raises(ValueError):
        release.safe_name(name)


def test_member_hash_still_matters_when_outer_zip_matches(tmp_path):
    name = tmp_path / "sample.zip"
    keys = ["model_card", "vectors", "checkpoint"]
    row = {}
    with zipfile.ZipFile(name, "w") as z:
        for k in keys:
            row[k + "_member"] = k
            row[k + "_sha256"] = hashlib.sha256(k.encode()).hexdigest()
            z.writestr(k, k if k != "vectors" else "altered")
        z.writestr("HASHES.sha256", "".join(f"{row[k + '_sha256']}  {k}\n" for k in keys))
    row["archive_bytes"] = str(name.stat().st_size)
    row["archive_sha256"] = hashlib.sha256(name.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="bad inner hash"):
        release.verify_endpoint(name, row)


def test_reject_bad_evidence_before_extraction(tmp_path):
    (tmp_path / release.BUNDLE).write_bytes(b"damaged")
    destination = tmp_path / "unpacked"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release.verify_evidence(tmp_path, destination)
    assert not destination.exists()
