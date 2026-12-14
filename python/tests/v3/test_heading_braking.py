import numpy as np
import pytest
import torch
from flytrack_v2.model.graph import GraphV2

from scripts.v3.compass_rest import init_core, resting
from scripts.v3.heading_braking import approach, drift, first
from scripts.v3.rebuild_budget import PHASES, VARIANTS, elapsed, replay_bytes, timing


def test_events_use_onsets_and_censor_short_windows():
    bearing = np.full(100, np.pi / 4)
    bearing[:4] = 1
    bearing[20:96] = -1
    d = np.full(100, 2.0)
    d[30:35] = 2.1
    assert first(abs(bearing) > np.pi / 4) == 20
    assert drift(bearing, d) == dict(
        deviation=20, far=30, deviation_first=True, recovered4=False, gap_s=0.5
    )
    assert drift(bearing[:-1], d[:-1])["recovered4"] is None
    bearing[95] = 0
    assert drift(bearing, d)["recovered4"]
    assert first(np.ones(4, bool)) is None
    assert drift(np.zeros(100), d)["deviation_first"] is False
    assert drift(bearing, np.zeros(100))["deviation_first"] is None


def test_last_second_checks_the_previous_actual_velocity_and_rejects_censoring():
    applied = np.zeros((2, 210, 2))
    applied[:, 159:179, 0] = np.array([0.3, 0.2])[:, None]
    applied[:, 179, 0] = 0.19
    b = np.zeros((2, 210))
    b[1] = np.pi / 3
    out = np.full_like(b, 0.1)
    out[0] = 0.2
    closing = np.roll(applied[..., 0], 1, axis=1) * np.cos(b) - out
    data = dict(
        live=np.ones_like(b, dtype=bool),
        applied=applied,
        command=applied.copy(),
        bearing=b,
        outward=out,
        closing=closing,
    )
    assert approach(data, 0, 1, 179) is None
    a = approach(data, 0, 1, 180)
    assert a["own_speed"] == pytest.approx(0.075)
    assert a["bearing"] == pytest.approx(0.125)
    assert a["target_motion"] == pytest.approx(-0.1)
    assert a["closing"] - a["ref_closing"] == pytest.approx(0.1)
    assert a["brake_limited_steps"] == 0
    data["live"][1, 179] = False
    assert approach(data, 0, 1, 180) is None
    data["live"][1, 179] = True
    data["closing"][0, 179] += 0.1
    with pytest.raises(AssertionError):
        approach(data, 0, 1, 180)


def test_rest_is_cpu_only_untrained_and_does_not_mutate_the_core():
    pair = np.arange(2, dtype=np.int64)
    zeros = np.zeros(2, dtype=np.uint8)
    weights = np.full(2, 12, dtype=np.float32)
    g = GraphV2(
        node_ids=pair,
        type_index=pair,
        type_names=np.array(["foo", "bar"]),
        side=np.array([-1, 1]),
        sign=np.array([1, -1]),
        pre=pair,
        post=pair[::-1].copy(),
        synapse_count=weights,
        input_mask=zeros,
        group_mask=zeros,
        brain_input_synapses=weights,
        subgraph_input_synapses=weights,
        protected=zeros,
    )
    c = init_core(g, 1)
    before = {k: v.detach().clone() for k, v in c.named_parameters()}
    x = resting(c)
    assert x["passed"] and x["blocks"][-1]["end_s"] == 64
    assert all(
        p.device.type == "cpu" and not p.requires_grad and torch.equal(p, before[k])
        for k, p in c.named_parameters()
    )


def test_budget_includes_interrupted_work_and_uncompressed_replay_states():
    assert elapsed([{"wall_s": t} for t in (3, 10, 1, 6, 2)]) == 18
    assert elapsed([{"wall_s": t} for t in (3, 10)]) == 10
    a, b = replay_bytes(8792), replay_bytes(8894)
    assert sum(b.values()) == 5_244_208_576
    assert sum(b.values()) - sum(a.values()) == 184 * 1024 * 102 * 2


def test_budget_normalizes_within_each_seed_and_rejects_unmatched_hardware():
    jobs = [
        dict(
            variant=v,
            seed=i,
            host=str(i),
            seconds={p: i * (2 if v == "ER2" else 1) for p in PHASES},
        )
        for i in range(1, 6)
        for v in VARIANTS
    ]
    estimate = timing(jobs, 3600)
    assert estimate["VO2"]["stage2"] == pytest.approx(5 * 190347 / 185261)
    assert estimate["ER2"]["stage1"] == pytest.approx(2 * estimate["VO2"]["stage2"])
    jobs[-1]["host"] = "other"
    with pytest.raises(ValueError, match="timing host"):
        timing(jobs, 3600)
