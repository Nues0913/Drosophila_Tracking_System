from pathlib import Path

import pytest
import yaml
from flytrack_v3.gates import KEYS, _validate, expected, primary_matrix


@pytest.fixture
def example():
    cfg = yaml.safe_load(
        (Path(__file__).resolve().parents[3] / "configs/v3/evaluation_protocol.yaml").read_text()
    )
    cfg["episodes_per_cell"] = 10
    cfg["statistics"]["bootstrap_resamples"] = 100
    rows = []
    for key in expected(cfg):
        v, s, w, _, scenario, e = key
        affected = w == "wind" and scenario == "occlusion"
        hit = affected and v == "VO2" and e % 100 < (s + 3)
        missed = (affected and v == "V3" and e % 100 < (2 + s)) or (v == "VO-late" and e % 100 < s)
        success = not (hit or missed)
        rows.append(
            {
                **dict(zip(KEYS, key, strict=True)),
                "noise_scale": 0.75 if scenario == "noise" else None,
                "success": success,
                "collision": hit,
                "contact": "target" if hit else "none",
                "steps": 520 if hit else 1200,
                "tracking_fraction": 0.85 if success else 0.4,
                "artifact_sha256": "d" * 64,
            }
        )
    return cfg, rows


def test_joint_gate_does_not_allow_stationary_policy(example):
    cfg, rows = example
    _validate(rows, cfg)
    assert cfg["gates"]["G-C"]["margin"] == -0.05
    for status in ("withdrawn", "draft", "frozen"):
        with pytest.raises(RuntimeError, match="R1.*withdrawn"):
            primary_matrix(rows, dict(cfg, status=status))
    for r in rows:
        if r["variant"] == "VO3":
            r.update(success=False, tracking_fraction=0.0)
    _validate(rows, cfg)
    with pytest.raises(RuntimeError, match="R1.*withdrawn"):
        primary_matrix(rows, cfg)


def test_disqualified_control_cannot_pass(example):
    cfg, rows = example
    for r in rows:
        if r["variant"] == "GRU3" and r["scenario"] == "normal":
            r.update(success=False, tracking_fraction=0.0)
    _validate(rows, cfg)
    with pytest.raises(RuntimeError, match="R1.*withdrawn"):
        primary_matrix(rows, cfg)


def test_missing_duplicate_and_nonfinite(example):
    cfg, rows = example
    for broken in (
        rows[:-1],
        rows + [rows[0]],
        [{**rows[0], "tracking_fraction": float("nan")}, *rows[1:]],
        [{**rows[0], "artifact_sha256": "1" * 64}, *rows[1:]],
    ):
        with pytest.raises(ValueError):
            _validate(broken, cfg)
        with pytest.raises(RuntimeError, match="R1.*withdrawn"):
            primary_matrix(broken, cfg)
