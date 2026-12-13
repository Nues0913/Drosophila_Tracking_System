import csv
import json
from collections import Counter
from dataclasses import asdict
from itertools import product
from types import SimpleNamespace

import pytest
from flytrack_v2.eval.stats import paired_comparison
from flytrack_v3.train import sha256

from python.tests.v3.r1_audit import r1_record
from scripts.v3 import recalculate, results
from scripts.v3.evaluate import CONFIG
from scripts.v3.recalculate import (
    check_file,
    cohort_counts,
    episode_order,
    identity,
    registered_tests,
)
from scripts.v3.registry import BACKBONES, ROOT, read, verify_sources
from scripts.v3.training_review import engineering


def design(cfg, split):
    variants = cfg["variants"] + (cfg["references"] if split == "formal" else [])
    for v, s, w, m in product(variants, cfg["train_seeds"], cfg["worlds"], cfg["motions"]):
        if v == "VO-late" and (w, m) != ("v1compat", "curved"):
            continue
        for entry in episode_order(cfg, v, s, w, split):
            yield dict(variant=v, train_seed=s, world=w, motion=m, **entry)


def test_withdrawn_registry_fails_closed_and_preserves_historical_digests():
    cfg = r1_record()
    # R1 is intentionally no longer executable. Never rewrite the frozen registry.
    with pytest.raises(
        ValueError, match=r"changed implementation: python/flytrack_v3/deployment\.py"
    ):
        verify_sources(cfg)
    manifest = ROOT / cfg["source"]["files"]
    assert sha256(manifest) == "032a4e47e51768fd6b22b9defc008b7e30f1a506771e22e47b8233b4ab709246"
    frozen = read(manifest)
    assert {name for name, digest in frozen.items() if sha256(ROOT / name) != digest} == {
        "python/flytrack_v3/deployment.py",
        "python/flytrack_v3/diagnostics.py",
        "python/flytrack_v3/distill.py",
        "python/flytrack_v3/gates.py",
        "python/flytrack_v3/learn.py",
        "python/flytrack_v3/train.py",
        "scripts/v3/collect_memory.py",
        "scripts/v3/evaluate.py",
        "scripts/v3/gazebo_cell.py",  # Host guard and schema 2 contract.
        "scripts/v3/pilot.py",
        "scripts/v3/selection.py",
        "scripts/v3/study.py",
        "scripts/v3/train.py",
        "scripts/v3/train_joint.py",
        "scripts/v3/train_memory.py",
    }


def test_design_counts_and_reference_seeds():
    cfg = r1_record()
    assert sha256(BACKBONES) == cfg["source"]["backbones_sha256"]
    db = SimpleNamespace(cfg=cfg, registry=read(BACKBONES))
    assert identity(db, {}, "VO-late", 5)[1] == db.registry["VO-late"]["0"]["weights.pt"]
    assert identity(db, {}, "VO2", 2)[0] == db.registry["VO2"]["2"]
    stages = Counter(x["stage"] for x in design(cfg, "selection"))
    assert stages == {0: 4800, 1: 19200, 2: 19200}
    rows = list(design(cfg, "formal"))
    assert cohort_counts(rows, cfg)["main"] == 56500
    with pytest.raises(ValueError):
        cohort_counts(rows[1:], cfg)
    with pytest.raises(ValueError):
        list(episode_order(cfg, "VO3", 1, "wind", "explore"))


def synthetic(row):
    hidden = row["scenario"] == "occlusion"
    result = dict(
        row,
        tracked_bits="ff" * 150,
        tracking_fraction=1.0,
        steps=1200,
        end_s=60.0,
        success=True,
        collision=False,
        contact="none",
        contact_phase=None,
        mean_distance_m=1.0,
        within_distance_fraction=1.0,
        mean_speed_m_s=0.25,
        bearing_error_deg=3.0,
        sxx=2.0,
        sxy=-0.1,
        aligned_sxx=1.0,
        aligned_sxy=0.1,
        n=1199,
        aligned_n=1000,
        reacquisition_time_s=0.1 if hidden else None,
        reacquisition_censored=False if hidden else None,
        onset_xy=[0.0, 0.0],
        survived_occlusion=hidden,
        fixed_window_tracking=1.0 if hidden else None,
    )
    lengths = (160, 599, 0, 441) if hidden else (1200, 0, 0, 0)
    for phase, n in zip(("before", "during", "gap", "after"), lengths, strict=True):
        result[phase + "_steps"] = n
        result[phase + "_tracking_fraction"] = 1.0 if n else None
    result["artifact_sha256"] = "a" * 64
    return result


def synthetic_report(rows, cfg):
    """Feed synthetic, failed comparisons to the report formatter only."""
    zeros = dict.fromkeys(cfg["train_seeds"], 0.0)
    primary = {"G-A": False, "collision_gate": False}
    for family in ("primary", "collision"):
        primary[family] = {
            name: dict(
                asdict(paired_comparison(name, zeros, zeros, "superiority", draws=100)),
                meets_gate=False,
            )
            for name in cfg["statistics"]["families"][family]
        }
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(recalculate, "primary_matrix", lambda *_: primary)
        return registered_tests(rows, cfg)


def test_small_complete_study_includes_both_controls_and_noise_levels():
    cfg = r1_record()
    cfg["episodes_per_cell"] = 1
    cfg["statistics"]["bootstrap_resamples"] = 100
    for k in ("primary", "sensitivity", "speed_clamp", "window_ablation", "episodes"):
        cfg["formal"][k] //= 100
    rows = [synthetic(r) for r in design(cfg, "formal")]
    with pytest.raises(RuntimeError, match="R1.*withdrawn"):
        registered_tests(rows, cfg)
    result = synthetic_report(rows, cfg)
    assert len(result["seed_cells"]) == 865 and len(result["cells"]) == 173
    assert not result["primary"]["G-A"]
    assert not result["primary"]["collision_gate"] and not result["A3"]["meets_gate"]
    assert result["E1"]["GRU3"]["meets_gate"] is None
    assert result["E1"]["VO3"]["wander"]["matched"] == 10
    assert not result["E1"]["VO3"]["meets_gate"]
    json.dumps(result, allow_nan=False)


def test_formal_loader_keeps_contact_diagnostics_through_aggregation(monkeypatch):
    cfg = r1_record()
    cfg["episodes_per_cell"] = 1
    cfg["statistics"]["bootstrap_resamples"] = 100
    for k in ("primary", "sensitivity", "speed_clamp", "window_ablation", "episodes"):
        cfg["formal"][k] //= 100

    def fake_cell(db, variant, seed, world, motion, models, split):
        identity = dict(variant=variant, train_seed=seed, world=world, motion=motion)
        rows = []
        for fields in episode_order(cfg, variant, seed, world, split):
            r = synthetic(dict(identity, **fields))
            if variant == "VO2" and r["scenario"] == "occlusion" and r["analysis"] == "main":
                r.update(
                    success=False,
                    collision=True,
                    contact="target",
                    contact_phase="after",
                    precontact=dict(
                        command=[[0.1, 0.0]] * 20,
                        applied=[[0.2, 0.0]] * 20,
                        d=[0.34] * 20,
                        bearing=[0.0] * 20,
                        closing=[0.25] * 20,
                        outward=[-0.05] * 20,
                        valid=[[1, 1, 1, 1]] * 20,
                    ),
                )
            rows.append(r)
        return rows, dict(identity, seconds=1, peak_mib=1, throughput=1, episodes="digest")

    monkeypatch.setattr(recalculate, "identity", lambda *args: ["a" * 64, "b" * 64])
    monkeypatch.setattr(recalculate, "check_file", fake_cell)
    rows, costs = recalculate.formal_rows(SimpleNamespace(cfg=cfg), {})
    assert len(costs) == 145
    assert all("tracked_bits" not in r for r in rows)
    diag = recalculate.summarize(rows, cfg)["all"]
    assert diag["contacts"]["VO2"]["classes"]["target"]["above_requested_speed"] == 10
    assert diag["transition"]["VO2"]["recovered_from_contact"] == 10


def test_check_file_refuses_wrong_stage_model_even_when_file_digest_matches(tmp_path):
    cfg = r1_record()
    cfg["selection_episodes_per_cell"] = 1
    db = SimpleNamespace(cfg=cfg, expected=sha256(CONFIG), require=lambda *args: tmp_path)
    models = ["a" * 64, "b" * 64, "c" * 64]
    rows = []
    for item in episode_order(cfg, "VO3", 1, "wind", "selection"):
        r = synthetic(item)
        r.update(
            commit=cfg["source"]["commit"],
            run_id="selection",
            train_seed=1,
            world="wind",
            motion="curved",
            variant="VO3" if r["stage"] else "VO2",
            artifact_sha256=models[r["stage"]],
        )
        rows.append(r)

    def review():
        data = tmp_path / "episodes.jsonl"
        data.write_text("".join(json.dumps(r) + "\n" for r in rows))
        (tmp_path / "manifest.json").write_text(
            json.dumps(
                dict(
                    source=cfg["source"]["commit"],
                    protocol=db.expected,
                    split="selection",
                    seed=1,
                    world="wind",
                    motion="curved",
                    variant="VO3",
                    episodes=sha256(data),
                    models={str(i): d for i, d in enumerate(models)},
                    counts={"0": 1, "1": 4, "2": 4},
                    seconds=1,
                )
            )
        )
        return check_file(db, "VO3", 1, "wind", "curved", models, "selection")

    assert review()[0] == rows
    rows[3]["artifact_sha256"] = models[2]
    with pytest.raises(ValueError, match="artifact_sha256"):
        review()


def test_throughput_counts_only_new_steps_and_all_registered_units():
    cfg = r1_record()
    refs = {"V1": {"steps_per_s": 2}, "V2": {"steps_per_s": 4}}
    records = [
        dict(
            variant=v,
            seed=s,
            costs=[
                dict(seed=s, stage=n, seconds=10, peak_mib=100, new_samples=20, cumulative=n * 20)
                for n in (1, 2)
            ],
        )
        for v, s in product(cfg["variants"], cfg["train_seeds"])
    ]
    results = engineering(records, refs, cfg)
    assert results["speed_passed"] and results["ratio"] == {"V1": 1.0, "V2": 0.5}
    assert results["total_steps"] == 1200
    for bad in [records[:-1], records + [records[0]]]:
        with pytest.raises(ValueError):
            engineering(bad, refs, cfg)
    records[1]["costs"][0]["seconds"] = float("nan")
    with pytest.raises(ValueError):
        engineering(records, refs, cfg)


def preview_study():
    cfg = r1_record()
    cfg["episodes_per_cell"] = 1
    cfg["statistics"]["bootstrap_resamples"] = 100
    for k in ("primary", "sensitivity", "speed_clamp", "window_ablation", "episodes"):
        cfg["formal"][k] //= 100
    formal = synthetic_report([synthetic(r) for r in design(cfg, "formal")], cfg)
    selection = {
        v: dict(
            choice=dict(scores={"0": dict(episodes=1), "1": dict(episodes=4)}, selected=1),
            training=[dict(costs=[dict(seed=1, stage=1, seconds=10)])],
        )
        for v in cfg["variants"]
    }
    costs = {v: dict(steps=10, seconds=10, steps_per_s=1, peak_mib=5) for v in cfg["variants"]}
    report = dict(
        formal=formal,
        protocol="a" * 64,
        engineering=dict(costs=costs),
        selection=dict(variants=selection, selected=dict.fromkeys(cfg["variants"], 1)),
    )
    return cfg, report


def test_offline_export_keeps_secondary_data_separate_and_links_exact_recount(tmp_path):
    cfg, report = preview_study()
    # A whole seed missing the measured interval still contributes to the fixed window.
    e1 = report["formal"]["E1"]["VO3"]
    e1["during"]["odor_swap"].pop(1)
    e1.update(eligible=False, tests={}, meets_gate=False)
    out = tmp_path / "review"
    digest = results.export(report, cfg, out)
    assert digest == sha256(out / "SHA256SUMS")
    for line in (out / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ")
        assert sha256(out / name) == expected
    page = (out / "index.html").read_text()
    raw = page.partition('<script id="study" type="application/json">')[2].partition("</script>")[0]
    payload = json.loads(raw)
    assert payload["report"] == sha256(out / "recount.json")
    assert all(row["analysis"] == "main" for row in payload["cells"])
    assert len(payload["cells"]) == 565
    assert payload["gates"]["E1"] is False
    assert not any(
        x["family"] == "attribution" and x["variant"] == "VO3" for x in payload["contrasts"]
    )
    with (out / "seed_cells.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 865 and rows[0]["contact_target"] == "0"
    with (out / "attribution.csv").open() as f:
        sample = next(
            r
            for r in csv.DictReader(f)
            if r["variant"] == "VO3"
            and r["motion"] == "all"
            and r["train_seed"] == "1"
            and r["intervention"] == "odor_swap"
        )
        assert sample["observed_window"] == "" and float(sample["fixed_window"]) == 1
    out2 = tmp_path / "duplicate"
    assert results.export(report, cfg, out2) == digest
    with pytest.raises(FileExistsError):
        results.export(report, cfg, out)


def test_bad_totals_leave_no_partial_export(tmp_path):
    cfg, report = preview_study()
    out = tmp_path / "review"
    cell = report["formal"]["cells"][0]
    cell["contact"] = {"wall": cell["episodes"]}
    with pytest.raises(ValueError, match="contact totals"):
        results.export(report, cfg, out)
    assert not out.exists()
    with pytest.raises(ValueError, match="protocol"):
        results.run(tmp_path / "incomplete", "0" * 64, out)
    assert not out.exists()
