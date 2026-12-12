"""Checks on feature access, causal training and checkpoint boundaries."""

import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v3.learn import load_memory, teacher_labels, train_memory
from flytrack_v3.memory import (
    INPUTS,
    NEURAL,
    VISUAL,
    MemoryActor,
    MemoryHead,
    receptors,
    visual_bank,
)


def test_receptors_respect_the_effective_sensor_mask_and_finite_floor():
    bank = visual_bank(SensorContractV2(), "cpu")
    obs = dict(vision=torch.rand(4, 2, 721), odor=torch.rand(4, 2), wind=torch.rand(4, 2))
    flags = torch.tensor(
        [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]
    )
    obs["odor"][2].zero_()
    original = receptors(obs, flags, bank)
    obs["vision"][0].fill_(float("nan"))
    obs["wind"][1].fill_(float("nan"))
    obs["odor"][1].fill_(float("nan"))
    torch.testing.assert_close(receptors(obs, flags, bank), original)
    assert original.isfinite().all() and original.shape == (4, INPUTS - NEURAL)
    assert not original[0, :VISUAL].any()
    assert not original[2, VISUAL + 2 : VISUAL + 4].any()
    with pytest.raises(ValueError):
        MemoryActor(None).act({"truth": None}, None)


@pytest.mark.parametrize("mode", ["all", "neural", "receptors"])
def test_memory_chunking_and_channel_ablation(mode):
    torch.manual_seed(198)
    net = MemoryHead(8, mode=mode)
    x = torch.randn(4, 9, INPUTS)
    whole, last = net(x, None)
    first, memory = net(x[:, :3], None)
    rest, final = net(x[:, 3:], memory)
    torch.testing.assert_close(whole, torch.cat((first, rest), 1))
    torch.testing.assert_close(final, last)
    masked = x.clone()
    if mode == "neural":
        masked[..., NEURAL:] = 99
    elif mode == "receptors":
        masked[..., :NEURAL] = -99
    torch.testing.assert_close(whole, net(masked, None)[0])


def test_training_restart_non_divisible_batches_and_reject_after_end(tmp_path):
    opts = dict(backbone="b", hashes=["h"], seed=19, hidden=8, batch=3, chunk=4)
    x = torch.randn(5, 10, INPUTS)
    y = teacher_labels(torch.randn(5, 10, 4), 0.68)
    y[0, 6:, 2] = 0
    run = tmp_path / "run"
    a = train_memory((x, y), tmp_path / "full", epochs=2, **opts)
    train_memory((x, y), run, epochs=1, **opts)
    b = train_memory((x, y), run, epochs=2, resume=True, **opts)
    assert a["steps"] == b["steps"] == 12
    assert a["samples"] == b["samples"] == 46
    assert a["losses"] == b["losses"]
    one = load_memory(run, "b")
    two = load_memory(tmp_path / "full", "b")
    torch.testing.assert_close(one(x, None)[0], two(x, None)[0], atol=0, rtol=0)
    with pytest.raises(ValueError):
        load_memory(run, "wrong")
    with pytest.raises(ValueError):
        train_memory((x, y), run, epochs=2, resume=True, **{**opts, "seed": 22})
    y[0, 8, 2] = 1.0
    with pytest.raises(ValueError):
        train_memory((x, y), tmp_path / "bad", epochs=2, **opts)
