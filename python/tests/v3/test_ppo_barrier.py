"""Tests for the training-only, pre-reset range and bearing penalties."""

import math
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.train.ppo import Rollout, critic_features
from flytrack_v2.world.v1compat import track_v2_reward
from flytrack_v3 import ppo_barrier as barrier

WALLS = (-4.0, -5.0, 4.0, 5.0)


def features(distance, degrees, time, hidden=True):
    """Use the frozen critic encoder, with the agent at the origin facing +x."""
    d, angle, time, occ = torch.broadcast_tensors(
        torch.as_tensor(distance).float(),
        torch.deg2rad(torch.as_tensor(degrees).float()),
        torch.as_tensor(time).float(),
        torch.as_tensor(hidden).float(),
        torch.zeros(4),
    )[:4]
    privileged = dict(
        agent_pose=torch.zeros(4, 3),
        agent_velocity=torch.zeros(4, 2),
        target_pose=torch.stack((d * angle.cos(), d * angle.sin(), torch.zeros(4)), dim=-1),
        target_velocity=torch.zeros(4, 2),
        occluded=occ,
        target_visible=1 - occ,
        wind_velocity=torch.zeros(4, 2),
        decoy_position=torch.zeros(4, 2),
        decoy_active=torch.zeros(4),
        time_s=time,
    )
    return critic_features(privileged, WALLS, 60, 0.5)


class Collector:
    walls = WALLS
    episode_seconds = 60.0

    def __init__(self, *states):
        self.worlds = [
            SimpleNamespace(
                num_envs=1,
                walls=self.walls,
                contract=SimpleNamespace(control_dt=0.05),
                agent_radius=0.18,
                target_radius=0.15,
                following=1.0,
                episode_seconds=self.episode_seconds,
                reward_kind="track_v2",
            )
            for _ in range(4)
        ]
        self.calls = []
        n = len(states) - 1
        self.batch = Rollout(
            code=torch.zeros(n, 4, 298),
            latent=torch.zeros(n, 4, 2),
            logp=torch.zeros(n, 4),
            features=torch.stack(states[:-1]),
            last_features=states[-1],
            reward=torch.ones(n, 4),
            terminated=torch.zeros(n, 4, dtype=torch.bool),
            truncated=torch.zeros(n, 4, dtype=torch.bool),
            final_features=torch.zeros(n, 4, 24),
            central=torch.zeros(4, 7),
            initial=torch.zeros(1, 7),
            speed_group=torch.tensor([[1, 2, 3, 1]] * n, dtype=torch.uint8),
            teacher_mean=torch.zeros(n, 4, 2),
            teacher_log_std=torch.zeros(2),
            speed_label=torch.zeros(n, 4),
            turn_label=torch.zeros(n, 4),
        )

    def collect_ppo(self, steps, *, kickstart):
        self.calls.append((steps, kickstart))
        return self.batch, dict(reward_per_step=self.batch.reward.mean())


def test_margins_respond_to_direction_before_failure_keep_actor_teacher_and_reward_separate():
    c = Collector(
        features([0.45, 1.85, 1, 1], [0, 0, 30, -30], 37.95),
        features([0.44, 1.86, 1, 1], [0, 0, 31, -31], 38, False),
    )
    original = c.batch
    snapshots = {k: v.clone() for k, v in vars(original).items()}
    changed, stats = barrier.collect(c, 1, kickstart=True)
    # All four final states would still qualify as tracked. Predicting the
    # one-second margin decay separates these actions from safe corrections.
    e = torch.tensor([0.8, 0.5, math.radians(5) / 0.5, math.radians(5) / 0.5])
    survival = torch.tensor([1 - 0.56 / 3, 1 - 0.86 / 3, 1, 1])
    expected = 0.15 * survival * e / (1 + e)
    torch.testing.assert_close(1 - changed.reward[0], expected, atol=4e-6, rtol=0)
    assert c.calls == [(1, True)] and not changed.reward.requires_grad
    assert changed is not original and changed.reward is not original.reward
    for field in fields(original):
        name = field.name
        torch.testing.assert_close(getattr(original, name), snapshots[name])
        if name != "reward":
            assert getattr(changed, name) is getattr(original, name)
    assert stats["reward_per_step"] == 1 and stats["barrier_active"] == 1
    assert stats["barrier_near"] == stats["barrier_far"] == 0.25
    assert stats["barrier_angle"] == 0.5
    assert set(stats) == barrier.FIELDS | {"reward_per_step"}
    barrier.check_metrics({k: float(v) for k, v in stats.items()}, True)


def test_inside_outside_recovery_wrapping_and_no_recurring_penalty_for_far_loss():
    c = Collector(
        features([1.99, 2.01, 0.45, 4.5], [44, 46, 0, -179], 12),
        features([2.01, 1.99, 0.46, 4.5], [46, 44, 0, 179], 12.05),
    )
    changed, stats = barrier.collect(c, 1, kickstart=False)
    assert c.calls == [(1, False)]
    assert 0 < changed.reward[0, 0] < 1
    assert torch.equal(changed.reward[0, 1:], torch.ones(3))
    assert stats["barrier_angle"] == stats["barrier_far"] == stats["barrier_active"] == 0.25
    assert stats["barrier_eligible"] == 1
    barrier.check_metrics({k: float(v) for k, v in stats.items()}, True)


def test_lower_bound_on_shaped_reward_matches_frozen_world_and_angle_wrap():
    d = [0.335, 1.97, 3.75, 4.1]
    c = Collector(features(d, [179, -179, 46, 175], 9), features(d, [-179, 179, 47, 177], 9.05))
    change = torch.tensor([[0.05, 0.15]] * 4)
    tracked = torch.zeros(4, dtype=torch.bool)
    hits = torch.zeros_like(tracked)
    distance = torch.tensor(d)
    base = track_v2_reward(tracked, distance, hits, change, 1.0)
    c.batch.reward[0] = base.float()
    changed, _ = barrier.collect(c, 1, kickstart=False)
    b = (1 - (distance - 1).abs() / 3).relu()
    assert (
        changed.reward[0] >= tracked.float() + 0.75 * b - 0.05 * change.norm(dim=-1) - 1e-6
    ).all()
    assert ((base - changed.reward[0]) <= 0.15 * b + 1e-6).all()
    # Signed angle crosses the branch cut in either direction at constant |angle|.
    # The only violation on those rows is their 134-degree bearing deficit.
    e = math.radians(134) / 0.5
    torch.testing.assert_close(
        (base.float() - changed.reward[0])[:2], 0.15 * b[:2] * e / (1 + e), atol=2e-6, rtol=0
    )
    assert changed.reward[0, -1] == c.batch.reward[0, -1]


def test_bootstrap_forced_cuts_not_subsequent_episode_exclude_natural_endings():
    c = Collector(
        features(1.99, 43, 18),
        features([0.5, 1, 1.98, 1.99], [176, 0, 42, 43], [0, 0, 18.05, 18.05]),
        features([0.51, 1, 1.97, 1], [175, 0, 41, 0], [0.05, 0.05, 18.1, 0]),
    )
    b = c.batch
    b.terminated[0, 0] = True
    b.reward[0, 0] = -10.0
    b.truncated[0, 1] = b.truncated[1, 3] = True
    b.final_features[0, 1] = features(2.01, 45, 18.05)[1]
    b.final_features[1, 3] = features(2.01, 45, 18.1)[3]
    changed, stats = barrier.collect(c, 2, kickstart=False)
    assert changed.reward[0, 0] == -10
    assert changed.reward[0, 1] < 1 and changed.reward[0, 1] == changed.reward[1, 3]
    assert changed.reward[0, 2] == changed.reward[1, 2] == 1
    assert stats["barrier_eligible"] == 7 / 8
    # Removing the cut would connect two different episodes.
    b.truncated[0, 1] = False
    with pytest.raises(ValueError, match="misaligned"):
        barrier.collect(c, 2, kickstart=False)


def test_visible_wall_catchup_and_no_trigger_do_not_change_reward():
    c = Collector(
        features(1.99, 45, 22, [0, 1, 0, 1]),
        features([2.01, 2.01, 2.01, 1.98], [48, 48, 48, 43], 22.05),
    )
    c.batch.speed_group[0] = torch.tensor([0, 0, 4, 1])
    changed, stats = barrier.collect(c, 1, kickstart=False)
    assert torch.equal(changed.reward, c.batch.reward)
    assert stats["barrier_eligible"] == 0.25 and stats["barrier_active"] == 0
    barrier.check_metrics({k: float(v) for k, v in stats.items()}, True)


@pytest.mark.parametrize(
    "bad",
    [
        "nan",
        "inf",
        "grad",
        "unit",
        "group",
        "visible",
        "cut",
        "overlap",
        "geometry",
        "timing",
        "reward",
        "shape",
    ],
)
def test_invalid_transitions_fail_closed(bad):
    c = Collector(features(1, 45, 12), features(1.01, 48, 12.05))
    b = c.batch
    if bad == "nan":
        b.features[0, 0, 2] = float("nan")
    elif bad == "inf":
        b.last_features[0, 3] = float("inf")
    elif bad == "grad":
        b.features.requires_grad_(True)
    elif bad == "unit":
        b.last_features[2, 3:5] = 0
    elif bad == "group":
        b.speed_group[0, 0] = 5
    elif bad == "visible":
        b.features[0, 0, 16] = 0
    elif bad == "cut":
        b.truncated[0, 0] = True
    elif bad == "overlap":
        b.truncated[0, 0] = b.terminated[0, 0] = True
    elif bad == "geometry":
        c.worlds[0].target_radius = 0.16
    elif bad == "timing":
        c.worlds[3].contract.control_dt = 0.1
    elif bad == "reward":
        c.worlds[1].reward_kind = "v1"
    else:
        b.final_features = b.final_features[:, :, :23]
    with pytest.raises(ValueError):
        barrier.collect(c, 1, kickstart=False)


def test_recipe_and_persisted_metrics_are_self_consistent():
    spec = barrier.recipe()
    assert spec["scales"] == [0.1, 0.1, 0.5] and spec["groups"] == [1, 2, 3]
    spec["groups"].append(4)
    assert barrier.recipe()["groups"] == [1, 2, 3]
    c = Collector(features(1, 45, 12), features(1.01, 48, 12.05))
    _, stats = barrier.collect(c, 1, kickstart=False)
    row = {k: float(v) for k, v in stats.items()}
    barrier.check_metrics({}, False)
    barrier.check_metrics(row, True)
    with pytest.raises(ValueError):
        barrier.check_metrics(row, False)
    with pytest.raises(ValueError):
        barrier.check_metrics({}, True)
    for edit in (
        dict(barrier_extra=0),
        dict(barrier_cost_mean=float("nan")),
        dict(barrier_cost_peak=0.2),
        dict(barrier_reward=0.0),
        dict(barrier_active=0),
        dict(barrier_near=0.6, barrier_far=0.6),
        dict(barrier_angle=0),
        dict(reward_per_step=True),
    ):
        with pytest.raises(ValueError):
            barrier.check_metrics(dict(row, **edit), True)
