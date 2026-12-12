import json
from copy import deepcopy

import pytest
from flytrack_v3.causal_review import (
    SENSORS,
    STAGES,
    TIMES,
    analyze_episode,
    pool,
    trace_delays,
    validate_controller,
)

from scripts.v3.deployment_matrix import cells
from scripts.v3.deployment_review import compare, outcome
from scripts.v3.evaluate import protocol_files


def examples(n=5):
    cfg, _ = protocol_files()
    cfg["deployment"]["latency"]["episodes"] = 1
    resets = [
        dict(event="reset", stamp_ns=0, dropped=[]),
        dict(event="reset", stamp_ns=50_000_000, dropped=[3]),
    ]
    commands = []
    traces = []
    for j in range(n):
        stamp = 100_000_000 + j * 50_000_000
        start = stamp + 10_000_000_000
        end = start + 10_000_000
        t = dict(
            command_sequence=j,
            command_sim_stamp_ns=stamp,
            clock_domain="test",
            control_started_monotonic_ns=start,
            command_published_monotonic_ns=end,
            causal_clock_valid=True,
            samples=[],
            episode_id=0,
        )
        for i, name in enumerate(SENSORS):
            times = [start - (4 - k) * 1_000_000 * (i + 1) for k in range(4)]
            t["samples"].append(
                dict(
                    sensor=name,
                    source_stamp_ns=stamp - 1,
                    clock_domain="test",
                    causal_clock_valid=True,
                    **dict(zip(TIMES, times, strict=True)),
                )
            )
        cmd = dict(
            event="command",
            sequence=j,
            stamp_ns=stamp,
            valid=[True] * 4,
            sensor_stamps_ns=[stamp - 1] * 4,
            started_ns=start,
            published_ns=end,
            thread_cpu_ns=9_000_000,
            action=[0.3, -0.1],
            armed=True,
            inference=True,
        )
        commands.append(cmd)
        traces.append(t)
    row = dict(
        episode_id=0,
        causal_wall_trace_samples=n,
        causal_wall_invalid_traces=0,
        causal_wall_trace_coverage=1.0,
        sample_coverage=1.0,
        inference_wall_samples=n,
        expected_samples=n,
    )
    for key, q in zip(
        (*STAGES, "sensor_to_command"), (4.0, 4.0, 4.0, 4.0, 10.0, 26.0), strict=True
    ):
        for p in (50, 95):
            row[f"{key}_wall_p{p}_ms"] = q
    return cfg, commands, resets, traces, row


def events(resets, commands):
    return ["logger noise"] + ["CONTROL " + json.dumps(r) for r in resets + commands]


def test_oldest_sensor_with_out_of_order_records_and_separate_cpu():
    cfg, commands, resets, traces, row = examples()
    idx, rs = validate_controller(events(resets, commands), "wind", 0.2)
    summary, delays = analyze_episode(row, traces[::-1], idx, rs, "wind", cfg)
    assert summary["complete"]
    assert summary["dropped_on_reset"] == 1
    assert summary["sim_hz"] == summary["wall_hz"] == 20.0
    assert summary["quantiles"]["sensor_to_command"]["p95_ms"] == 26.0
    assert summary["quantiles"]["thread_cpu"]["p95_ms"] == 9.0
    result = pool([summary], delays, cfg)
    assert result["passed"]
    cfg["deployment"]["latency_p95_strict_max_ms"] = 26.0
    assert not pool([summary], delays, cfg)["passed"]
    with pytest.raises(ValueError, match="block"):
        pool([summary] * 2, delays, cfg)
    with pytest.raises(ValueError, match="observations"):
        pool([summary], dict(delays, thread_cpu=[]), cfg)


def test_invalid_clocks_cannot_be_counted_and_duplicates_cannot_inflate_n():
    cfg, cmd, rs, ts, row = examples(4)
    idx, _ = validate_controller(events(rs, cmd), "wind", 0.2)
    ts[0]["samples"][0]["clock_domain"] = "another"
    with pytest.raises(ValueError, match="inconsistent"):
        trace_delays(ts[0], cmd[0], "wind")
    ts[0]["samples"][0]["causal_clock_valid"] = False
    ts[0]["causal_clock_valid"] = False
    row.update(causal_wall_trace_coverage=0.75, causal_wall_invalid_traces=1)
    ep, times = analyze_episode(row, ts, idx, rs, "wind", cfg)
    assert ep["valid_samples"] == 3 and not ep["complete"]
    assert not pool([ep], times, cfg)["passed"]
    with pytest.raises(ValueError, match="duplicate"):
        analyze_episode(row, [ts[0]] * 4, idx, rs, "wind", cfg)
    with pytest.raises(ValueError, match="coverage"):
        analyze_episode(dict(row, causal_wall_trace_coverage=1.0), ts, idx, rs, "wind", cfg)
    with pytest.raises(ValueError, match="latency"):
        analyze_episode(dict(row, sensor_to_command_wall_p50_ms=19), ts, idx, rs, "wind", cfg)


@pytest.mark.parametrize("key", ["sensor", "epoch", "action", "armed", "time", "event", "sequence"])
def test_corrupt_control_state_rejected(key):
    _, cmd, rs, _, _ = examples()
    if key == "sensor":
        cmd[-1]["sensor_stamps_ns"][0] = 56_000_000
    if key == "epoch":
        cmd[0]["sensor_stamps_ns"][-1] = rs[-1]["stamp_ns"]
    if key == "action":
        cmd[0]["action"][1] = float("nan")
    if key == "armed":
        cmd[0]["armed"] = False
    if key == "time":
        cmd[1]["started_ns"] = cmd[0]["published_ns"] - 1
    if key == "event":
        cmd[-1]["event"] = "failure"
    if key == "sequence":
        cmd.pop(1)
    with pytest.raises(ValueError):
        validate_controller(events(rs, cmd), "wind", 0.2)


def test_disabled_watchdog_channel_stops_and_missing_inference_trace():
    cfg, cmd, rs, ts, row = examples()
    for i, c in enumerate(cmd):
        c["sensor_stamps_ns"] = c["sensor_stamps_ns"][:3]
        c["valid"] = c["valid"][:3]
        if i == 0:
            c.update(action=[0, 0], armed=False, inference=False, valid=[False, True, True])
        if i == 4:
            c.update(action=[0, 0], inference=False, valid=[False] * 3)
    control, _ = validate_controller(events(rs, cmd), "v1compat", 0.2)
    assert not control[4]["inference"] and control[4]["armed"]
    cfg, cmd, rs, ts, row = examples()
    idx, _ = validate_controller(events(rs, cmd), "wind", 0.2)
    del ts[2]
    ep, delays = analyze_episode(dict(row, causal_wall_trace_samples=4), ts, idx, rs, "wind", cfg)
    assert ep["missing_traces"] == 1 and not pool([ep], delays, cfg)["passed"]


def test_pooled_p95_differs_from_mean_of_episode_p95_and_ignores_pauses():
    cfg, _ = protocol_files()
    cfg["deployment"]["latency"]["episodes"] = 2
    e = dict(
        command_intervals=99,
        sim_ns=4_950_000_000,
        wall_ns=6_000_000_000,
        missing_periods=0,
        complete=True,
        valid_samples=100,
        samples=100,
    )
    delays = dict(sensor_to_command=[10.0] * 100 + [58.0] * 100)
    res = pool([e, e], delays, cfg)
    assert res["frequency_passed"] and not res["latency_passed"]
    assert res["wall_hz"] == 16.5 and res["sim_hz"] == 20
    assert res["quantiles"]["sensor_to_command"]["p95_ms"] == 58.0
    res = pool([e, dict(e, missing_periods=1)], dict(sensor_to_command=[10.0] * 200), cfg)
    assert res["latency_passed"] and not res["frequency_passed"]


def test_contact_validation_and_paired_failures_count_as_concordant():
    cfg, _ = protocol_files()
    collision = dict(
        contact="target",
        success=0.0,
        samples=120,
        collision_rate=1.0,
        tracked_fraction=0.99,
        reason="collision",
        sample_coverage=1.0,
        duration_s=60.0,
        elapsed_s=6.0,
        measured_duration_s=6.0,
        expected_samples=120,
        valid_episode=True,
    )
    lost = outcome(collision, cfg, False)
    assert lost == outcome(collision, cfg, True)
    with pytest.raises(ValueError, match="success"):
        outcome(dict(collision, success=1.0), cfg, False)
    with pytest.raises(ValueError, match="contact"):
        outcome(dict(collision, contact="unknown"), cfg, True)
    with pytest.raises(ValueError, match="coverage"):
        outcome(dict(collision, sample_coverage=0.96), cfg, True)
    table = {
        str(c.path): [
            dict(decision=dict(environment_seed=c.base + i), outcome=lost)
            for i in range(c.episodes)
        ]
        for c in cells(cfg, "planar")
    }
    a = dict(cells=table)
    b = deepcopy(a)
    groups = compare(a, b, cfg)
    assert sum(g["matched"] for g in groups.values()) == 96
    c = next(cells(cfg, "planar"))
    b["cells"][str(c.path)][0]["outcome"] = dict(lost, contact="wall")
    b["cells"][str(c.path)][1]["outcome"] = None
    g = compare(a, b, cfg)[f"{c.variant}/{c.world}"]
    assert g["matching_success"] == 23 and g["matching_contact"] == 22 and not g["passed"]


def test_full_matrix_roundtrip_and_mutation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from flytrack_v3.train import sha256

    from scripts.v3 import deployment_matrix as matrix
    from scripts.v3 import deployment_review as review
    from scripts.v3.registry import write_new

    cfg, commands, resets, traces, raw = examples()
    d = cfg["deployment"]
    d["actors"] = ["VO3"]
    d["worlds"] = ["wind"]
    d["pairing"]["episodes_per_cell"] = 1
    d["episodes_per_actor_world"] = 1
    cfg.update(motions=["curved"], scenarios=["normal"], episode_seconds=0.25)
    actors = tmp_path / "actors"
    library = tmp_path / "so"
    library.write_bytes(b"cpu")
    card = "4" * 64
    manifest = dict(
        actors=[dict(variant="VO3", files={"model_card.json": card})],
        seal="8" * 64,
        compact=sha256(library),
    )
    write_new(actors / "deployment.json", manifest)
    for module in (review, matrix):
        monkeypatch.setattr(module, "protocol_files", lambda _: (cfg, {}))
        monkeypatch.setattr(module, "check_manifest", lambda *_: manifest)
    # This fixture writes synthetic rows. No Gazebo process or host is used.
    monkeypatch.setattr(matrix, "check_external", lambda args: None)
    monkeypatch.setenv("FLYTRACK_CLOCK_DOMAIN", "test")
    monkeypatch.setenv("FLYTRACK_V3_COMMAND_LOG", "1")
    files = []

    def simulate(args, cfg, cell, folder, base, n):
        data = folder / "data"
        data.mkdir(parents=True)
        common = dict(
            variant="VO3", target_motion="curved", scenario="normal", seed=1, model_card_sha256=card
        )
        e = dict(
            common,
            episode_id=0,
            success=1.0,
            collision_rate=0.0,
            contact="none",
            samples=5,
            tracked_fraction=1.0,
            duration_s=0.25,
            environment_seed=base,
            reason="scenario_complete",
        )
        if args.engine == "gazebo":
            e.update(raw, elapsed_s=0.25, valid_episode=True, measured_duration_s=0.25)
            (data / "policy.log").write_text("\n".join(events(resets, commands)) + "\n")
            files.append(data / "control_traces.jsonl")
            files[-1].write_text("".join(json.dumps(t) + "\n" for t in traces))
            launch = dict(
                variant="VO3",
                training_seed=1,
                card=card,
                compact=sha256(library),
                arguments=dict(
                    world=cell.world,
                    scenario=cell.scenario,
                    motion=cell.motion,
                    base=base,
                    episodes=n,
                    seconds=0.25,
                    policy_cpu=None,
                    clock_ms=10,
                ),
            )
            write_new(data / "launch.json", launch)
        else:
            e["world"] = "wind"
        path = data / "episodes.jsonl"
        path.write_text(json.dumps(e) + "\n")
        if args.engine == "planar":
            write_new(
                data / "manifest.json",
                dict(
                    common,
                    world="wind",
                    count=n,
                    base=base,
                    seconds=0.25,
                    compact=sha256(library),
                    episodes=sha256(path),
                ),
            )

    monkeypatch.setattr(matrix, "execute", simulate)
    for engine in ("planar", "gazebo"):
        args = SimpleNamespace(
            actors=actors,
            compact=library,
            engine=engine,
            clock_ms=10,
            policy_cpu=None,
            expected="gold",
            out=tmp_path / engine,
        )
        assert matrix.run(args) == 0
        assert matrix.run(args) == 0

    def check():
        return review.calculate(actors, tmp_path / "planar", tmp_path / "gazebo", "gold")

    assert check()["passed"]
    files[0].write_text("changed\n")
    with pytest.raises(ValueError, match="files"):
        check()
