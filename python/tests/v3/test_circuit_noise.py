"""Recover the training sampler and count per-update loss mass."""

import pytest
import torch

from scripts.v3.circuit_noise import group_labels, loss_mass, schedule


def test_schedule_follows_gpu_style_per_update_calls():
    g = torch.Generator().manual_seed(41)
    draws = torch.stack([torch.randint(9, (4,), generator=g) for _ in range(12)])
    args = dict(seed=41, batch=4)
    assert torch.equal(schedule(9, args, 12, "cpu", g.get_state()), draws)
    with pytest.raises(ValueError):
        schedule(9, args, 11, "cpu", g.get_state())


def test_partial_and_empty_batches_do_not_reweight_the_total():
    counts = torch.tensor([64, 1, 0])
    draws = torch.tensor([[0, 1], [1, 1], [2, 2]])
    mask = torch.tensor([False, True, False])
    report = loss_mass(counts, draws, mask)
    assert report["sampled_steps"] == 3
    assert report["mass"] == pytest.approx((1 / 65 + 1) / 3)
    assert report["batches_with_steps"] == 2
    with pytest.raises(ValueError):
        loss_mass(counts, draws, mask.float())


def test_collector_label_order_matches_across_rounds():
    a = dict(world="wind", episodes=[1, 2, 3, 4], counts=[2, 1, 1, 0], motion_wander=[0, 1, 1, 0])
    b = dict(
        world="v1compat", episodes=[1, 2, 3, 4], counts=[1, 0, 1, 2], motion_wander=[1, 0, 1, 1]
    )
    world, case, motion = group_labels([a, b], dict(worlds=["v1compat", "wind"]), "cpu")
    assert world.tolist() == [1] * 4 + [0] * 4
    assert case.tolist() == [0, 0, 1, 2, 0, 2, 3, 3]
    assert motion.tolist() == [0, 1, 1, 0, 1, 0, 1, 1]
