import json
import shutil
from dataclasses import replace

import pytest

from scripts.v3.deployment_matrix import Cell, cells, first_valid, infrastructure, scenario_hashes
from scripts.v3.evaluate import protocol_files
from scripts.v3.registry import ROOT, write_new


def test_relocated_scenarios_must_match_frozen_inputs(tmp_path):
    cfg, _ = protocol_files()
    manifest = cfg["source"]["files"]
    original = scenario_hashes(cfg)
    assert len(original) == 4
    for name in [manifest, *original]:
        dst = tmp_path / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dst)
    assert scenario_hashes(cfg, tmp_path) == original
    (tmp_path / "configs/scenarios/normal.yaml").write_text("tampered")
    with pytest.raises(ValueError, match="changed scenario"):
        scenario_hashes(cfg, tmp_path)
    (tmp_path / manifest).write_text("{}")
    with pytest.raises(ValueError, match="source manifest"):
        scenario_hashes(cfg, tmp_path)


def test_pairing_grid_and_latency_offsets():
    cfg, _ = protocol_files()
    planar = list(cells(cfg, "planar"))
    gazebo = list(cells(cfg, "gazebo"))
    assert len(planar) == 32 and len(gazebo) == 36 and gazebo[:32] == planar
    assert sum(c.episodes for c in planar) == 96
    assert sum(c.episodes for c in gazebo) == 156
    assert len({c.path for c in gazebo}) == 36
    for cell in gazebo:
        assert cell.base == 1460100000 + (1000 if cell.purpose == "latency" else 0)
    cfg["deployment"]["latency"]["offset"] = 2
    with pytest.raises(ValueError, match="matrix"):
        list(cells(cfg, "gazebo"))


def test_failed_or_slow_but_valid_episodes_stand(tmp_path):
    cfg, _ = protocol_files()
    cell = Cell("pair", "VO3", "wind", "curved", "normal", 1460100000, 3)
    card, binary = "c" * 64, "3" * 64
    attempts = []

    def launch(path, base, count):
        attempts.append((path.name, base, count))
        folder = path / "data"
        args = dict(
            world="wind",
            scenario="normal",
            motion="curved",
            base=base,
            episodes=count,
            seconds=60.0,
        )
        write_new(
            folder / "launch.json",
            dict(arguments=args, variant="VO3", training_seed=1, card=card, compact=binary),
        )
        with (folder / "episodes.jsonl").open("x") as f:
            for i in range(count):
                r = dict(
                    model_card_sha256=card,
                    variant="VO3",
                    seed=1,
                    episode_id=i,
                    environment_seed=base + i,
                    target_motion="curved",
                    scenario="normal",
                    success=0.0,
                    collision_rate=1.0,
                    duration_s=60.0,
                    reason="scenario_complete",
                    valid_episode=i != 1,
                    sample_coverage=1.0 if i != 1 else 0.76,
                    sensor_to_command_wall_p95_ms=150.0,
                )
                f.write(json.dumps(r) + "\n")

    outcomes = first_valid(tmp_path, cell, "gazebo", cfg, card, binary, launch)
    assert attempts == [("initial", 1460100000, 3), ("retry-1", 1460100001, 1)]
    assert [r["attempt"] for r in outcomes] == ["initial", "retry-1", "initial"]
    assert not any(r["unavailable"] for r in outcomes)
    assert first_valid(tmp_path, cell, "gazebo", cfg, card, binary) == outcomes
    launch(tmp_path / "retry-0", cell.base, 1)
    with pytest.raises(ValueError, match="retry of valid"):
        first_valid(tmp_path, cell, "gazebo", cfg, card, binary)


def test_missing_samples_retried_exactly_once(tmp_path):
    cfg, _ = protocol_files()
    cell = next(cells(cfg, "gazebo"))
    called = []

    def interrupted(path, base, n):
        path.mkdir()
        called.append((base, n))

    result = first_valid(tmp_path, cell, "gazebo", cfg, "a", "b", interrupted)
    assert called == [(cell.base, 3)] + [(cell.base + i, 1) for i in range(3)]
    assert all(r["unavailable"] for r in result)
    valid = dict(
        valid_episode=True,
        reason="scenario_complete",
        sample_coverage=0.98,
        causal_wall_trace_samples=100,
        causal_wall_invalid_traces=6,
    )
    assert not infrastructure(valid, "gazebo", cell, cfg)
    latency = replace(cell, purpose="latency")
    assert infrastructure(valid, "gazebo", latency, cfg)
    assert infrastructure(dict(valid, causal_wall_invalid_traces=5), "gazebo", latency, cfg) is None


def test_ros_matrix_requires_no_statistics_or_training_framework():
    import subprocess
    import sys

    from flytrack_v3.train import sha256

    from scripts.v3.checks import protocol_files as deployed_protocol
    from scripts.v3.evaluate import CONFIG
    from scripts.v3.registry import ROOT

    expected = sha256(CONFIG)
    assert deployed_protocol(expected) == protocol_files(expected)
    with pytest.raises(ValueError, match="frozen"):
        deployed_protocol("changed")
    code = """
import sys
sys.modules["gymnasium"] = None
sys.modules["scipy"] = None
from scripts.v3.deployment_matrix import cells, protocol_files
cfg, _ = protocol_files(sys.argv[1])
assert len(list(cells(cfg, 'gazebo'))) == 36
"""
    subprocess.run([sys.executable, "-c", code, expected], cwd=ROOT, check=True)
