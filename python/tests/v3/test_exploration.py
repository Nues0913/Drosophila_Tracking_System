"""PPO explores in training only. The actor's deterministic path stays frozen."""

from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.interfaces import ActionDistribution
from flytrack_v3.exploration import exploration_spec, training_distribution

from scripts.v3.circuit_ppo import check_history, configure_reward, parameters


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.log_std = torch.nn.Parameter(torch.tensor([-0.43, -0.94]), requires_grad=False)

    def _distribution(self, mean):
        return ActionDistribution(mean, self.log_std, 0.5, 1.5)


def test_scoped_latent_std_leaves_reference_and_mode_unchanged():
    policy, teacher = Actor(), Actor()
    original = policy.log_std.detach().clone()
    mean = torch.tensor([[1.0, -0.2], [0.0, 0.1]], requires_grad=True)
    dist = policy._distribution(mean)
    reference = dist.mode().detach().clone()
    cfg = {"exploration": exploration_spec()}
    g = torch.Generator().manual_seed(123)
    noise = torch.randn(mean.shape, generator=g)
    with pytest.raises(RuntimeError, match="end"):
        with training_distribution(policy, cfg) as width:
            draw = policy._distribution(mean)
            assert torch.equal(draw.mode(), reference)
            assert torch.equal(policy.log_std, original)
            assert torch.equal(teacher._distribution(mean).log_std, original)
            assert set(policy.state_dict()) == {"log_std"}
            torch.testing.assert_close(width.exp(), original.exp() / 8)
            command, latent = draw.sample(g.manual_seed(123))
            torch.testing.assert_close(latent, mean + noise * (original.exp() / 8))
            assert torch.equal(command, dist.squash(latent))
            x = latent.detach()
            density = draw.log_prob(x)
            expected = torch.distributions.Normal(mean, original.exp() / 8).log_prob(x).sum(-1)
            torch.testing.assert_close(density, expected)
            assert not torch.equal(density, dist.log_prob(x))
            density.sum().backward()
            assert torch.isfinite(mean.grad).all() and policy.log_std.grad is None
            with pytest.raises(ValueError):
                with training_distribution(policy, cfg):
                    pytest.fail()
            raise RuntimeError("end")
    assert "_distribution" not in vars(policy)
    assert torch.equal(policy._distribution(mean).log_std, original)
    assert torch.equal(policy._distribution(mean).mode(), reference)


def test_registered_exploration_is_a_single_factor():
    cfg = parameters(256, 306)
    args = dict(
        parent="VO2",
        seed=1,
        applied_ratio=False,
        approach_cost=False,
        small_exploration=True,
        speed_control=None,
        anchor="vo2",
        offset=0,
        every=48,
        chemical_factor=1,
        tau_factor=1,
        max_delta=0.25,
    )
    selected = configure_reward(cfg, SimpleNamespace(**args))
    assert selected == dict(cfg, exploration=exploration_spec()) and "exploration" not in cfg
    for change in (
        dict(speed_control=["a", "b"]),
        dict(applied_ratio=True),
        dict(approach_cost=True),
        dict(offset=50),
        dict(anchor="stage1"),
        dict(every=20),
        dict(parent="RW2"),
    ):
        with pytest.raises(ValueError):
            configure_reward(cfg, SimpleNamespace(**(args | change)))
    for edited in (dict(applied_ratio={}), dict(approach_cost={}), dict(exploration={"factor": 1})):
        with pytest.raises(ValueError):
            check_history([{}], selected | edited, 1)
        with pytest.raises(ValueError):
            with training_distribution(Actor(), selected | edited):
                pytest.fail()
