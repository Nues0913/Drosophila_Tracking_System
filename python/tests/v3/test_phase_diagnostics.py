import numpy as np
import pytest
import torch

from scripts.v3.phase_closed import intervene
from scripts.v3.phase_common import MODELS, N, arms, numbers
from scripts.v3.phase_gate import causal_gate, duration, interval, memory_gate, resistance


def test_grid_is_fixed_and_non_overlapping():
    panels = [
        numbers(k, i, smoke)
        for smoke in (True, False)
        for k in ("closed", "probe")
        for i in range(4)
    ]
    assert len(set(sum(panels, []))) == sum(map(len, panels))
    counts = sum(len(arms(model, "baseline")) for model in MODELS)
    assert counts == 30 and (counts + 5) * 8 * N == 17920 and (counts + 10) * 8 * N == 20480
    with pytest.raises(ValueError):
        arms("bv", "cut")


def test_timing_is_arm_local_and_only_one_axis_changes():
    keys = arms("ap", "baseline")
    command = torch.arange(42, dtype=torch.float32).reshape(7, 3, 2)
    delayed = command + 100
    out = intervene(command, delayed, keys)
    assert torch.equal(out[:2], command[:2])
    assert torch.equal(out[2, :, 0], delayed[2, :, 0]) and torch.equal(
        out[2, :, 1], command[2, :, 1]
    )
    assert torch.equal(out[3, :, 1], delayed[3, :, 1]) and torch.equal(
        out[3, :, 0], command[3, :, 0]
    )
    assert torch.equal(out[4:, :, 1], command[4:, :, 1])
    assert torch.equal(out[4:, :, 0], torch.tensor([0.18, 0.20, 0.22])[:, None].expand(3, 3))


def test_persistence_requires_correct_sign_and_sustained_loss():
    traces = np.ones((5, 80)) * 0.1
    traces[1, 10:14] = 0
    traces[2, 17:22] = -1.0
    traces[3, :] = 0.045
    traces[4, :] = -1.0
    x = duration(traces, traces[:, :5].max(1))
    np.testing.assert_allclose(x, [4, 4, 0.85, 0, 0])
    traces[0, 0] = np.nan
    with pytest.raises(ValueError):
        duration(traces, np.ones(5))
    data = np.ones((2, 2, 20))
    data[0, 1] = -1
    np.testing.assert_equal(resistance(data, 1), [100, 50])


def test_gate_locks_one_sided_and_world_directions():
    zeros = np.zeros((4, N))
    a = dict(seconds=zeros, brief=zeros, reverse=zeros)
    b = dict(seconds=zeros + 0.5, brief=zeros + 5, reverse=zeros - 5)
    assert memory_gate(a, b)["eligible"]
    assert not memory_gate(a, dict(b, reverse=zeros - 5.0001))["eligible"]
    assert not memory_gate(a, dict(b, seconds=zeros + 0.499))["eligible"]
    assert not memory_gate(a, dict(b, seconds=np.vstack([np.ones((2, N)) * 2, zeros[:2]])))[
        "eligible"
    ]
    assert not memory_gate(a, a)["eligible"]
    with pytest.raises(ValueError):
        interval(zeros[:3])


def test_disability_in_both_windows_does_not_meet_specificity():
    quality = np.full((4, 4, 2, N), 500.0)
    time = np.ones((4, 4, N))
    quality[0] -= 60
    time[0] = 0.5
    assert not causal_gate(time, quality, 0.5)["eligible"]
    quality[0, :, 1] = 500
    assert causal_gate(time, quality, 0.5)["eligible"]
    assert not causal_gate(time, quality, 1.5)["eligible"]


def test_incompatible_or_unpinned_inputs_are_rejected(tmp_path):
    from scripts.v3.phase_common import checked_files

    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="registered"):
        checked_files(tmp_path)


def test_primary_gate_uses_correct_windows_and_balanced_mirrors():
    from scripts.v3.phase_decision import primary

    arrays = {
        k: np.zeros((1, 2, steps, 2))
        for k, steps in (("intact_hold", 600), ("intact_brief", 25), ("intact_reverse", 25))
    }
    arrays["intact_hold"][0, :, :, 1] = np.array([0.06, -0.06])[:, None]
    arrays["intact_brief"][0, :, :5, 1] = np.array([1.0, -1.0])[:, None]
    arrays["intact_reverse"][0, :, 20:25, 1] = np.array([-1.0, 1.0])[:, None]
    data = primary(arrays)
    np.testing.assert_array_equal(data["seconds"], [4.0])
    assert data["brief"][0] == data["reverse"][0] == 0.0
    arrays["intact_brief"][0, 1, 20:25, 1] = -0.2
    arrays["intact_reverse"][0, :, :5, 1] = np.array([-1.0, 1.0])[:, None]
    again = primary(arrays)
    assert again["brief"][0] == 50.0 and again["reverse"][0] == 100.0


def test_rotation_keeps_path_length_and_endpoints():
    from scripts.v3.phase_stimulus import rotate

    xy = torch.tensor([[[2.0, 0.0], [0.0, 0.0]], [[2.0, 0.0], [0.0, 0.0]]], dtype=torch.float64)
    q = rotate(xy, torch.tensor([[0.0], [np.pi]], dtype=torch.float64))
    torch.testing.assert_close(q[0], -q[1])
    torch.testing.assert_close(torch.linalg.norm(q, dim=-1), torch.linalg.norm(xy, dim=-1))


def test_losing_half_gain_without_temporal_selectivity_is_not_enough():
    t = np.ones((4, 4, N))
    scores = np.full((4, 4, 2, N), 510)
    scores[0, :, 0] -= 51
    t[0] = 0.91
    assert not causal_gate(t, scores, 0.5)["eligible"]


def test_score_boundary_uses_unrounded_distance_even_on_reset():
    from unittest.mock import patch

    from flytrack_v2.contracts import SensorContractV2
    from flytrack_v3.diagnostics import DiagnosticWorld

    from scripts.v3.odor_timing import classify

    world = DiagnosticWorld(SensorContractV2(), 3, "normal", options={"episode_seconds": 0.05})
    world.reset()
    d = torch.tensor([2.0 - 1e-8, 2.0, 2.0 + 1e-8], dtype=torch.float64)
    with patch.object(world, "_distance_bearing", return_value=(d, torch.zeros_like(d))):
        result = world.step(torch.zeros(3, 2))
    info = result.info
    assert result.truncated.all()
    assert info["distance_m"].dtype == torch.float32
    assert info["distance_m"].tolist() == [2.0, 2.0, 2.0]
    assert info["episode_within_distance_fraction"].tolist() == [1.0, 1.0, 0.0]
    assert torch.equal(info["score_distance_m"], d)
    assert info["score_distance_m"].dtype == torch.float64
    d.zero_()
    z = info["score_distance_m"][2].item()
    distances = np.r_[np.full(240, 2.5), z, np.ones(959)]
    row = dict(collision=False, steps=1200, within_distance_fraction=959 / 1200, success=False)
    assert classify(row, distances) == ("too_far", 240)
    with pytest.raises(ValueError, match="distance classification mismatch"):
        classify(row, distances.astype(np.float32))
