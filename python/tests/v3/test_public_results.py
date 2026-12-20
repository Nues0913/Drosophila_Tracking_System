"""The public summary is usable without the research runs or model weights."""

import csv
import hashlib
import json

import pytest

from scripts.v3 import check_results as results


def source(name):
    return results.DOCS / results.TABLES / name


def modified(tmp_path, name, edit):
    with source(name).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    edit(rows)
    target = tmp_path / name
    with target.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    return target


def test_published_counts_and_paired_flows():
    counts = results.counts(source("counts.csv"))
    pairs = results.transitions(source("transitions.csv"), counts)
    text = results.report(counts, pairs)
    assert len(counts) == 1344 and len(pairs) == 20
    assert "success 196 -> 170, contact 415 -> 247, too_far 311 -> 520" in text
    assert "gained 96, lost 122, contact -> success 72, contact -> too_far 126" in text
    assert "visual V3 -> VO3: success 45 -> 170" in text
    assert "success 339 -> 391, contact 393 -> 205, too_far 204 -> 332" in text
    assert text.count("without_seed1 (n=800)") == 2


def test_duplicate_cells_cannot_mask_a_missing_seed(tmp_path):
    def duplicate(rows):
        rows[-1] = rows[0]

    with pytest.raises(ValueError, match="duplicate cell"):
        results.counts(modified(tmp_path, "counts.csv", duplicate))


def test_balanced_but_wrong_aggregate(tmp_path):
    def change(rows):
        row = next(r for r in rows if r["train_seeds"] == "without_seed1" and int(r["success"]))
        row["success"] = int(row["success"]) - 1
        row["other_miss"] = int(row["other_miss"]) + 1

    with pytest.raises(ValueError, match="aggregate success"):
        results.counts(modified(tmp_path, "counts.csv", change))


@pytest.mark.parametrize("side", ["VO2", "VO3"])
def test_stratum_mismatch_even_with_correct_total(tmp_path, side):
    def swap(rows):
        a = next(r for r in rows if int(r["n"]))
        b = next(
            r
            for r in rows
            if all(r[k] == a[k] for k in results.PAIR_KEYS if k != side) and r[side] != a[side]
        )
        a["n"] = int(a["n"]) - 1
        b["n"] = int(b["n"]) + 1

    pairs = modified(tmp_path, "transitions.csv", swap)
    with pytest.raises(ValueError, match=side + " margin"):
        results.transitions(pairs, results.counts(source("counts.csv")))


def test_zero_cells_required_and_negative_counts_rejected(tmp_path):
    counts = results.counts(source("counts.csv"))
    zero = modified(
        tmp_path,
        "transitions.csv",
        lambda rows: rows.remove(next(r for r in rows if r["n"] == "0")),
    )
    with pytest.raises(ValueError, match="transition grid"):
        results.transitions(zero, counts)
    bad = modified(tmp_path, "transitions.csv", lambda rows: rows[0].update(n="-1"))
    with pytest.raises(ValueError, match="negative count"):
        results.transitions(bad, counts)


def test_inventory_checks_both_the_source_and_the_table(tmp_path, monkeypatch):
    index = tmp_path / "inventory.json"
    index.write_text(
        json.dumps({"files": {"sample": {"bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}}})
    )
    with pytest.raises(ValueError, match="unexpected evidence"):
        results.compare_files(index, tmp_path)
    monkeypatch.setattr(results, "INVENTORY_SHA256", hashlib.sha256(index.read_bytes()).hexdigest())
    monkeypatch.setattr(results, "EVIDENCE_FILES", {"sample": "copy"})
    copy = tmp_path / "copy"
    copy.write_bytes(b"x")
    results.compare_files(index, tmp_path)
    copy.write_bytes(b"y")
    with pytest.raises(ValueError, match="differs"):
        results.compare_files(index, tmp_path)
