"""The counterfactual runner isolates rows and uses genuine paired observations."""

from pathlib import Path

import pytest
import torch
import yaml
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.eval.runner import rotate_wind
from flytrack_v2.world.v1compat import V1CompatWorld
from flytrack_v3.batch import Experiments, blocks, set_noise

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def config():
    p = yaml.safe_load((ROOT / "configs/v3/evaluation_protocol.yaml").read_text())
    return p, yaml.safe_load((ROOT / p["parent"]).read_text())


def test_sensitivity_noise_matches_dedicated_reference_world(config):
    cfg, v2 = config
    contract = SensorContractV2()
    groups = blocks(cfg, "VO3", "wind")

    def world(names, scale):
        noise = {k: v * scale for k, v in v2["scenarios"]["noise"]["base_at_scale_1"].items()}
        return V1CompatWorld(contract, len(names), names, scenario_configs={"noise": noise})

    batch = world([g[1] for g in groups], cfg["noise_scale"])
    set_noise(batch, groups, 1, v2)
    seeds = torch.full((len(groups),), 101, dtype=torch.long)
    obs = batch.reset(None, seeds)
    for index, (_, scenario, scale) in enumerate(groups):
        if scenario == "noise":
            other = world(["noise"], scale)
            reference = other.reset(None, seeds[:1])
            for name, values in obs.items():
                torch.testing.assert_close(values[index], reference[name][0])


def test_intervention_slice_does_not_reach_main_or_leak_time(config):
    class Echo:
        def act(self, obs, mask):
            self.obs = obs
            return torch.zeros((len(obs["odor"]), 2))

        def reset(self, batch, device):
            pass

    policy = Echo()
    cfg, _ = config
    groups = blocks(cfg, "VO3", "wind")
    n = len(groups)
    actor = Experiments(policy, groups, 1, cfg, SensorContractV2())
    actor.reset(n, "cpu")
    obs = dict(
        wind=torch.randn(n, 2),
        odor=torch.rand(n, 2),
        vision=torch.rand(n, 2, 721),
        valid=torch.ones(n, 4),
    )
    expected = {k: v.clone() for k, v in obs.items()}
    for i in (0, 159, 160, 759, 760):
        actor.step = i
        action = actor.act(obs, None)
        for index, (kind, _, _) in enumerate(groups):
            assert action[index, 0].item() == pytest.approx(0.2 if kind == "speed_clamp" else 0)
            wanted = {k: v[index] for k, v in expected.items()}
            if 160 <= i < 760:
                if kind == "odor_swap":
                    wanted["odor"] = wanted["odor"].flip(-1)
                if kind == "wind_rotate":
                    wanted = rotate_wind(90, 45)(wanted)
            assert set(policy.obs) == set(wanted)
            for k in wanted:
                torch.testing.assert_close(policy.obs[k][index], wanted[k])
    torch.testing.assert_close(obs, expected)
    assert len(blocks(cfg, "VO-late", "v1compat")) == 1
    assert len(blocks(cfg, "VO3", "wind", secondary=False)) == 4
    assert len(blocks(cfg, "VO2", "wind")) == 4
    assert len(blocks(cfg, "GRU3", "wind")) == 8


def test_gru_has_the_same_window_controls_but_no_speed_test(config):
    cfg, _ = config
    kinds = [label for label, _, _ in blocks(cfg, "GRU3", "wind")]
    assert kinds[-2:] == ["odor_swap", "wind_rotate"]
    assert "speed_clamp" not in kinds
    assert len(blocks(cfg, "GRU3", "v1compat")) == 6
    assert len(blocks(cfg, "GRU3", "wind", secondary=False)) == 4
