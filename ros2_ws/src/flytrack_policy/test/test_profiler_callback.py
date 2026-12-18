import json
from types import SimpleNamespace

import numpy as np
import pytest


class FakeRuntime:
    def __init__(self):
        self.armed = False
        self.stamps = np.full(3, np.nan)
        self.last_inference_latency_ms = None
        self.last_profile_spans_ns = {}
        self._ticks = iter(
            [
                ValueError("synthetic tick failure"),
                (np.array([0.1, 0.0]), None, np.array([False, False, False])),
            ]
        )

    def tick(self, now):
        result = next(self._ticks)
        if isinstance(result, Exception):
            raise result
        return result

    def reset(self, minimum_stamp=None):
        pass


class FakeTracer:
    def __init__(self):
        self.sequence = 0
        self.latest = [None, None, None]
        self.emitted = []

    def command(self, *args, **kwargs):
        sequence = self.sequence
        self.emitted.append(sequence)
        self.sequence += 1
        return sequence, "publisher_called"


@pytest.mark.parametrize("audit", [False, True])
def test_control_callback_does_not_claim_trace_for_failed_tick(
    tmp_path, monkeypatch, capsys, audit
):
    pytest.importorskip("torch")
    from flytrack_policy import node
    from flytrack_policy.node import ConnectomePolicyNode
    from flytrack_policy.profiling import PolicyProfiler

    monkeypatch.setattr(node, "AUDIT_COMMANDS", audit)
    # A synthetic callback can finish within a single tick of a virtual CPU
    # clock. Check exact elapsed time and the failed tick's separate start.
    ticks = iter([100, 500, 825])
    monkeypatch.setattr(
        node,
        "time",
        SimpleNamespace(monotonic_ns=node.time.monotonic_ns, thread_time_ns=lambda: next(ticks)),
    )
    output_path = tmp_path / "callback-profile.jsonl"
    profiler = PolicyProfiler(enabled=True, output_path=str(output_path))
    tracer = FakeTracer()
    clock_time = SimpleNamespace(
        nanoseconds=1_000_000_000,
        to_msg=lambda: SimpleNamespace(
            sec=1,
            nanosec=0,
        ),
    )
    logger = SimpleNamespace(error=lambda *args, **kwargs: None)
    fake_node = SimpleNamespace(
        profiler=profiler,
        tracer=tracer,
        runtime=FakeRuntime(),
        get_clock=lambda: SimpleNamespace(now=lambda: clock_time),
        command_publisher=SimpleNamespace(publish=lambda message: None),
        publish_stop=lambda: None,
        latency_publisher=SimpleNamespace(publish=lambda message: None),
        get_logger=lambda: logger,
        last_activity_stamp=-float("inf"),
    )

    ConnectomePolicyNode.control_callback(fake_node)
    ConnectomePolicyNode.control_callback(fake_node)
    profiler.close()

    records = [json.loads(line) for line in output_path.read_text().splitlines()]
    commands = [row for row in records if row["event"] == "command_profile"]
    assert [(row["command_sequence"], row["control_trace_sequence"]) for row in commands] == [
        (0, None),
        (1, 0),
    ]
    assert [row["control_trace_status"] for row in commands] == [
        "not_submitted",
        "publisher_called",
    ]
    assert tracer.emitted == [0]
    events = [
        json.loads(line.removeprefix("CONTROL "))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("CONTROL ")
    ]
    if audit:
        assert [row["event"] for row in events] == ["failure", "command"]
        assert events[1]["sequence"] == 0
        assert events[1]["sensor_stamps_ns"] == [None] * 3
        assert events[1]["valid"] == [False] * 3
        assert events[1]["published_ns"] >= events[1]["started_ns"]
        assert events[1]["thread_cpu_ns"] == 325 and not events[1]["inference"]
        assert next(ticks, None) is None
    else:
        assert events == []
        assert next(ticks) == 100


def test_optional_timer_phase_never_publishes_or_changes_control_period():
    from flytrack_policy.node import control_timer

    timers = []
    events = []
    now = SimpleNamespace(nanoseconds=0)

    def timer(dt, callback, autostart=True):
        t = SimpleNamespace(
            period=dt,
            active=autostart,
            cb=callback,
            cancel=lambda: events.append(("stop", dt)),
            reset=lambda: events.append(("start", dt)),
        )
        timers.append(t)
        return t

    node = SimpleNamespace(
        create_timer=timer,
        control_callback=lambda: events.append("cmd"),
        get_clock=lambda: SimpleNamespace(now=lambda: now),
    )
    default = control_timer(node, 0.05, None)
    assert default.active and default.period == 0.05 and len(timers) == 1
    with pytest.raises(ValueError):
        control_timer(node, 0.05, "55")
    with pytest.raises(ValueError):
        control_timer(node, 0.1, "10")
    controlled = control_timer(node, 0.05, "10")
    assert not controlled.active and controlled.cb is node.control_callback
    boot = timers[-1]
    for now.nanoseconds in (0, 20_000_000, 30_000_000, 50_000_000):
        boot.cb()
    assert events == []
    now.nanoseconds = 60_000_000
    boot.cb()
    assert events == [("stop", 0.01), ("start", 0.05)]
