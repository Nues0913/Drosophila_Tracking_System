"""The mechanism intervention has no training or deployment entry point."""

from types import SimpleNamespace

import pytest
import torch

from scripts.v3.circuit_exchange import (
    ARMS,
    Parallel,
    check_pairing,
    coefficient,
    compare,
    target_audit,
)


class Actor:
    def reset(self, size, device):
        self.initial = torch.zeros(size, device=device)

    def act(self, obs, reset):
        if reset is not None:
            self.initial[reset] = 0
        self.initial += obs["x"]
        self.features = self.initial[:, None]
        return self.initial.clone()


def test_independent_state_and_local_reset_per_arm():
    group = Parallel([Actor() for _ in ARMS])
    with pytest.raises(ValueError):
        group.reset(9, "cpu")
    group.reset(8, "cpu")
    x = torch.arange(8, dtype=torch.float32)
    assert torch.equal(group.act({"x": x}, None), x)
    mask = torch.tensor([False, True, True, False, False, False, True, True])
    expected = torch.where(mask, 0.0, x) + 1
    assert torch.equal(group.act({"x": torch.ones(8)}, mask), expected)
    assert torch.equal(group.features.flatten(), expected)


def test_initial_and_live_external_controls_must_match():
    x = torch.arange(8.0).view(2, 2, 2).repeat(4, 1, 1)
    assert check_pairing(x, 4) == 0
    x[6, 1, 0] = 11
    live = torch.ones(8, 2, dtype=torch.bool)
    with pytest.raises(ValueError):
        check_pairing(x, 4, live)
    live[6, 1] = False
    assert check_pairing(x, 4, live) == 0
    with pytest.raises(ValueError):
        check_pairing(x, 4)


def test_single_precommitted_fit_only(tmp_path):
    path = tmp_path / "capacity.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="registered"):
        coefficient(path, SimpleNamespace(), {})


def test_only_earlier_contact_may_stop_at_a_different_physics_substep():
    times = torch.tensor([[0.04, 0.0], [0.05, 0.10], [0.05, 0.10]], dtype=torch.float64)
    live = times > 0
    hit = times == 0.04
    trace = dict(
        time=times, live=live, collision=hit, end=hit.clone(), target=times[..., None].clone()
    )
    report = target_audit(trace, 3, 0.05)
    assert report["aligned_pairs"] == 2 and report["target_pose_error"] == 0
    assert report["unequal_terminal_pairs"] == 2
    assert report["unequal_terminal_pose_gap"] == pytest.approx(0.01)
    trace["collision"][0, 0] = False
    with pytest.raises(ValueError, match="short step"):
        target_audit(trace, 3, 0.05)
    trace["collision"][0, 0] = True
    trace["target"][2, 1] += 0.01
    with pytest.raises(ValueError, match="equal times"):
        target_audit(trace, 3, 0.05)


def test_effects_use_own_hash_and_deny_incomplete_episodes():
    identities = {name: {"artifact": name * 2} for name in ARMS}
    rows = [
        dict(
            scenario="normal",
            episode_seed=100,
            success=True,
            collision=False,
            contact="none",
            command_m_s=0.2,
            tracking_fraction=1.0,
            steps=1200,
        )
        for _ in ARMS
    ]
    effects = compare(rows, [100], identities)
    assert effects["parent"]["normal"]["success"] == 1
    assert rows[2]["artifact_sha256"] == "corecore"
    rows[2]["steps"] -= 1
    with pytest.raises(ValueError):
        compare(rows, [100], identities)
    rows[2]["steps"] += 1
    rows[2]["episode_seed"] += 1
    with pytest.raises(ValueError):
        compare(rows, [100], identities)
