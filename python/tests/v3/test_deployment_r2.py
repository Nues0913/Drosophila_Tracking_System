"""Offline checks for registered circuits. No launch, live release, ROS, or GPU."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from flytrack_v2.model.policy import _PolicyV2
from flytrack_v3 import portable
from flytrack_v3.causal_review import analyze_episode, pool, validate_controller
from flytrack_v3.gates_r2 import noninferiority
from flytrack_v3.train import sha256

from python.tests.v3.test_causal_review import events, examples
from python.tests.v3.test_circuit_portable import miniature
from scripts.v3 import deployment_matrix as matrix
from scripts.v3 import deployment_r2 as deploy
from scripts.v3 import gazebo_cell
from scripts.v3.deployment_review import outcome


def test_cache_survives_device_move(tmp_path, monkeypatch):
    # Keep V2's actual _apply, refresh_rest_state, cache key and weight installation.
    p = _PolicyV2.__new__(_PolicyV2)
    torch.nn.Module.__init__(p)
    p._rest_cache = None
    p.graph = SimpleNamespace(node_ids=np.array([3, 7]))
    p.core = torch.nn.Module()
    for key in portable.PLASTIC:
        p.core.register_parameter(key.split(".")[1], torch.nn.Parameter(torch.zeros(2)))
    p.core.plastic_index = torch.tensor([0])
    p.core.signed_fraction = torch.ones(2)
    p.core.weight_values = lambda: torch.ones(2)
    p._dynamics_parameters = p.parameters
    p.rest_state = lambda: p.core.tau_theta[None].clone()
    circuit = torch.nn.Module()
    circuit.policy = p
    circuit.contract = object()
    weights = portable.changes(p)
    circuit.initial_dynamics = portable.fingerprint(weights)
    weights["core.tau_theta"][0] = 0.125
    card = miniature(tmp_path)
    torch.save(weights, tmp_path / "vectors.pt")
    card.update(frozen=portable.frozen_fingerprint(p), dynamics=portable.fingerprint(weights))
    monkeypatch.setattr(portable, "inspect", lambda _: card)
    monkeypatch.setattr(portable, "load_circuit", lambda *_: circuit)
    monkeypatch.setattr(portable, "quiet", lambda _: dict(eligible=True))
    actor, _, _ = portable.load_bundle(tmp_path, offline=True)
    assert not actor.training and actor.policy._rest_cache is not None
    key, state = actor.policy._rest_cache
    assert key == p._rest_cache_key() and state[0, 0].item() == 0.125


def test_exact_registered_pair_and_the_original_draft_rejection(tmp_path, monkeypatch):
    cfg, _ = deploy.protocol_files(sha256(deploy.PROTOCOL))
    assert cfg["deployment"]["actors"] == ["VO3", "V3"]
    assert cfg["deployment"]["train_seed"] == 1
    assert cfg["episode_seeds"]["deployment"] == 1383000000
    assert portable.RELEASES == {
        "9d83e0fa77de48b9fc82bc7de52392f01c95fc8ba75bc4af1b4c5fe857f4fe26",
        "a6fd67a7ccffcdea8dc820ffced3a0c28625c4e14cac89a30559a305b5c4acc5",
    }
    assert cfg["seal"] == "46d003beab24ef5d531950a1b5051741ca65b89e202458669ad72a6d5516998f"
    assert cfg["compact"] == "91c97f08fb499df2a354266a9bbee30028fcf84923e19f865a814a174d271b48"
    assert cfg["occlusion_views"] == dict(
        training="hide_target", planar="blackout", gazebo="blackout"
    )
    assert matrix.scenario_hashes(cfg) == cfg["scenario_sha256"]
    cfg.update(status="draft", compact=None, seal=None)
    cfg["deployment"].update(actors=[], train_seed=None)
    cfg["episode_seeds"]["deployment"] = None
    file = tmp_path / "draft.yaml"
    file.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(deploy, "PROTOCOL", file)
    with pytest.raises(ValueError, match="frozen"):
        deploy.protocol_files(sha256(deploy.PROTOCOL))


def test_direct_cell_stops_before_any_worker(monkeypatch):
    monkeypatch.delenv("FLYTRACK_V3_BATCH_ORIGIN", raising=False)
    monkeypatch.setattr(gazebo_cell.subprocess, "Popen", lambda *_a, **_k: pytest.fail("launch"))
    with pytest.raises(PermissionError, match="Notify"):
        gazebo_cell.run(SimpleNamespace())
    monkeypatch.setenv("FLYTRACK_V3_BATCH_ORIGIN", sha256("/proc/sys/kernel/random/boot_id"))
    with pytest.raises(PermissionError, match="local"):
        gazebo_cell.run(SimpleNamespace())
    monkeypatch.setattr(gazebo_cell, "check_external", lambda _: None)
    monkeypatch.delenv("FLYTRACK_V3_BATCH_PROTOCOL", raising=False)
    with pytest.raises(PermissionError, match="batch"):
        gazebo_cell.run(SimpleNamespace())


@pytest.fixture
def matrix_fixture(tmp_path, monkeypatch):
    folder = tmp_path / "actors"
    compact = tmp_path / "cpu-binary-fixture"
    compact.write_bytes(b"fixture only")
    rows = []
    for variant, parent in (("VO3", "VO2"), ("V3", "V2")):
        model = folder / variant / "s1"
        miniature(model, parent, step=306)
        rows.append(dict(variant=variant, seed=1, files=deploy.inventory(model)))
    seal = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    cfg = yaml.safe_load(deploy.PROTOCOL.read_text())
    cfg.update(status="frozen", compact=sha256(compact), seal=seal)
    cfg["episode_seeds"]["deployment"] = 100000
    cfg["deployment"].update(actors=["VO3", "V3"], train_seed=1)
    protocol = tmp_path / "test-protocol.yaml"
    protocol.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(deploy, "PROTOCOL", protocol)
    expected = sha256(protocol)
    cfg, _ = deploy.protocol_files(expected)
    table = dict(
        schema_version=2, protocol=expected, seal=seal, compact=cfg["compact"], actors=rows
    )
    record = folder / "deployment.json"
    record.write_text(json.dumps(table))
    return folder, folder / "VO3/s1", cfg, expected, table, compact


def test_incomplete_deployment_cannot_be_frozen(matrix_fixture):
    _, _, cfg, _, _, _ = matrix_fixture
    cfg["deployment"]["actors"] = ["VO3"]
    deploy.PROTOCOL.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="unregistered"):
        deploy.protocol_files(sha256(deploy.PROTOCOL))


def test_schema_two_manifest_binds_registered_bundle(matrix_fixture, monkeypatch):
    folder, _, cfg, expected, table, _ = matrix_fixture
    record = folder / "deployment.json"
    with pytest.raises(ValueError, match="registered"):
        deploy.check_manifest(folder, cfg, expected)
    monkeypatch.setattr(
        portable, "RELEASES", frozenset(sha256(f) for f in folder.glob("*/s1/SHA256SUMS"))
    )
    assert deploy.check_manifest(folder, cfg, expected) == table
    record.write_text(json.dumps(dict(table, seal="d" * 64)))
    with pytest.raises(ValueError, match="manifest"):
        deploy.check_manifest(folder, dict(cfg, seal="d" * 64), expected)
    (folder / "VO3/s2").mkdir()
    with pytest.raises(ValueError):
        deploy.check_manifest(folder, cfg, expected)


def test_fixed_horizon_and_truth_coverage_are_independent():
    cfg = yaml.safe_load(deploy.PROTOCOL.read_text())
    row = dict(
        tracked_samples=912,
        within_distance_samples=1100,
        samples=1140,
        scoring_samples=1200,
        tracked_fraction=0.76,
        within_distance_fraction=1100 / 1200,
        success=0.0,
        contact="none",
        collision_rate=0.0,
        duration_s=60,
        elapsed_s=60,
        episode_start_ns=0,
        episode_end_ns=60 * 10**9,
        sample_coverage=0.95,
        expected_samples=1200,
        measured_duration_s=60,
        valid_episode=True,
    )
    assert not outcome(row, cfg, True)["success"]
    for corruption in (
        dict(tracked_fraction=0.8, success=1.0),
        dict(scoring_samples=1140),
        dict(within_distance_samples=911),
        dict(episode_end_ns=1),
    ):
        with pytest.raises(ValueError):
            outcome(dict(row, **corruption), cfg, True)
    row.update(
        tracked_samples=120,
        within_distance_samples=120,
        samples=120,
        tracked_fraction=0.1,
        within_distance_fraction=0.1,
        collision_rate=1.0,
        contact="wall",
        sample_coverage=1.0,
        expected_samples=120,
        elapsed_s=6,
        measured_duration_s=6,
        episode_end_ns=6 * 10**9,
    )
    assert not outcome(row, cfg, True)["success"]


def test_all_missing_still_advances_once_only_after_arming():
    _, cmd, resets, _, _ = examples()
    for i in (0, 2):
        cmd[i].update(valid=[False] * 4, inference=bool(i), armed=bool(i), action=[0, 0])
    validate_controller(events(resets, cmd), "wind", 0.2, schema_version=2)
    with pytest.raises(ValueError, match="watchdog"):
        validate_controller(events(resets, cmd), "wind", 0.2)
    cmd[2]["action"] = [0.1, 0]
    with pytest.raises(ValueError, match="watchdog"):
        validate_controller(events(resets, cmd), "wind", 0.2, schema_version=2)


def test_duplicate_or_late_commands_cannot_hide_behind_20hz():
    cfg, cmd, resets, traces, row = examples()
    cfg["schema_version"] = 2
    row.update(episode_start_ns=50_000_000, episode_end_ns=300_000_000)
    cmd[1]["stamp_ns"] = cmd[0]["stamp_ns"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_controller(events(resets, cmd), "wind", 0.2, schema_version=2)
    for skew, start, ok in [(0, 50_000_000, True), (25_000_000, 50_000_000, False), (0, 0, False)]:
        row["episode_start_ns"] = start
        cmd[1]["stamp_ns"] = traces[1]["command_sim_stamp_ns"] = 150_000_000 + skew
        idx, rs = validate_controller(events(resets, cmd), "wind", 0.2, schema_version=2)
        summary, raw = analyze_episode(row, traces, idx, rs, "wind", cfg)
        assert summary["sim_hz"] == 20
        assert (summary["max_gap_ns"] <= 50_000_000) == ok
        assert pool([summary], raw, cfg)["frequency_passed"] == ok


def test_positive_noninferiority_margin_is_negated_once():
    scores = {i: 0.75 for i in range(1, 6)}
    assert noninferiority("paired", scores, scores, margin=0.05, draws=100).threshold == -0.05
    for bad in (-0.05, 0, True, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive"):
            noninferiority("paired", scores, scores, margin=bad)


def test_cell_metadata_and_root_contract_without_launch(matrix_fixture, tmp_path, monkeypatch):
    folder, model, cfg, expected, table, compact = matrix_fixture
    monkeypatch.setattr(
        portable, "RELEASES", frozenset(sha256(f) for f in folder.glob("*/s1/SHA256SUMS"))
    )
    monkeypatch.setattr(gazebo_cell, "check_external", lambda _: None)
    cell = next(matrix.cells(cfg, "gazebo"))
    root = tmp_path / "matrix"
    header = dict(
        engine="gazebo",
        protocol=expected,
        actors=sha256(folder / "deployment.json"),
        scenarios=matrix.scenario_hashes(cfg),
        compact=table["compact"],
        clock_ms=1,
        policy_cpu=None,
        world_version=portable.WORLD_VERSION,
        schema_version=2,
        occlusion_view="blackout",
    )
    args = SimpleNamespace(
        artifact=model,
        world=cell.world,
        motion=cell.motion,
        scenario=cell.scenario,
        seconds=60,
        compact=compact,
        narrow=None,
        clock_ms=1,
        policy_cpu=None,
    )

    def check(attempt, base, count, notice=""):
        args.base, args.episodes = base, count
        args.out = root / cell.path / attempt / "data"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        (root / "matrix.json").write_text(json.dumps(header))
        (args.out.parent / "started.json").write_text(json.dumps(dict(base=base, count=count)))
        monkeypatch.setenv("FLYTRACK_V3_BATCH_PROTOCOL", expected)
        monkeypatch.setenv("FLYTRACK_V3_BATCH_RETRY", notice)
        _, _, _, sensor = gazebo_cell.registered_attempt(args)
        assert sensor == model / "sensor_contract.json" and not args.out.exists()

    check("initial", cell.base, cell.episodes)
    with pytest.raises(ValueError, match="unregistered"):
        check("initial", cell.base + 1, cell.episodes)
    with pytest.raises(PermissionError, match="retry"):
        check("retry-1", cell.base + 1, 1)
    check("retry-1", cell.base + 1, 1, str(cell.path / "retry-1"))
    header["occlusion_view"] = "hide_target"
    with pytest.raises(ValueError, match="matching batch"):
        check("initial", cell.base, cell.episodes)


def test_cloud_budget_pause_preserves_order_and_requires_complete_index(
    matrix_fixture, tmp_path, monkeypatch
):
    folder, _, cfg, expected, table, compact = matrix_fixture
    monkeypatch.setattr(matrix, "check_manifest", lambda *_: table)
    plan = list(matrix.cells(cfg, "planar"))
    order = []
    reviewed = []

    def decide(path, cell, *unused):
        order.append(cell)
        return []

    def inspect(path, cell, *unused):
        assert (path / "result.json").exists()
        reviewed.append(cell)
        return []

    monkeypatch.setattr(matrix, "first_valid", decide)
    monkeypatch.setattr(matrix, "check_cell", inspect)
    monkeypatch.setattr(matrix, "execute", lambda *_: pytest.fail("no worker"))
    dest = tmp_path / "batch"
    args = SimpleNamespace(
        engine="planar",
        actors=folder,
        out=dest,
        expected=expected,
        compact=compact,
        policy_cpu=None,
        max_new_cells=0,
    )
    with pytest.raises(ValueError, match="at least one"):
        matrix.run(args)
    args.max_new_cells = 1
    assert matrix.run(args) == 3
    assert reviewed == order == plan[:1]
    assert not (dest / "index.json").exists()
    args.max_new_cells = len(plan) - 1
    assert matrix.run(args) == 0
    assert len(json.loads((dest / "index.json").read_text())["results"]) == len(plan)
    assert order == plan and reviewed == plan[:1] + plan
    assert matrix.run(args) == 0
    assert order == plan
