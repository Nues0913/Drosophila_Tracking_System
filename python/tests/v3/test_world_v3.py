"""Regression keys and boundaries for the versioned V3 world."""

import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from flytrack_v2.contracts import SensorContractV2
from flytrack_v2.world import rng
from flytrack_v3.diagnostics import DiagnosticWorld
from flytrack_v3.world import WORLD_VERSION, V3World

CONTRACT = SensorContractV2.from_json(
    Path(__file__).resolve().parents[3] / "configs/v2/sensor_contract.json"
)
SCENARIOS = ["normal", "occlusion", "noise", "conflict"]
PIXELS = [(1220101035, 1, 97, 231, 0.055338351426), (1220101041, 0, 1069, 48, 3.16553243628)]
GPU = pytest.param(
    "cuda",
    marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")],
)


def endpoint(key):
    """Prove this key reaches log1pf(-1) in the former fast path."""
    u = rng.uniform(rng.mix(key ^ 1))
    assert u < 1 and u.float() == 1
    assert torch.isneginf(torch.log1p(-u.float()))
    return rng.normal(key).item()


@pytest.mark.parametrize("device", ["cpu", GPU])
def test_held_puff_endpoint(device):
    seed, tick, seq = 2792156682896802, 3886, 278
    expected = endpoint(rng.key(rng.key(seed, 5, tick, seq), 0))
    assert expected == pytest.approx(-6.2836776238)
    world = V3World(CONTRACT, 1, wind={}, device=device)
    world.reset(episode_seeds=torch.tensor([seed]))
    s = world._state
    slot = seq % world.puff_capacity
    s["puff_seq"][0, slot] = seq
    s["tick"].fill_(tick - 1)
    world._plume_tick(s, torch.ones(1, device=device, dtype=torch.bool), s["target"][:, :2])
    assert s["puff_seq"][0, slot] == seq and torch.isfinite(s["puff_xy"]).all()
    dt = world.plume.integration_dt
    dx = s["puff_xy"][0, slot, 0] - s["wind"][0, 0] * dt
    z = dx / math.sqrt(2 * world.plume.turbulent_diffusion_m2_s * dt)
    assert z.item() == pytest.approx(expected, abs=1e-10)


@pytest.mark.parametrize("device", ["cpu", GPU])
@pytest.mark.parametrize("seed,eye,event,pixel,expected", PIXELS)
def test_mixed_vision_endpoint(device, seed, eye, event, pixel, expected):
    assert endpoint(rng.key(seed, 6 + eye, event, pixel + 2)) == pytest.approx(expected)
    world = DiagnosticWorld(
        CONTRACT,
        4,
        SCENARIOS,
        scenario_configs={"noise": {"image_dropout": 0.0, "brightness_std": 0.0}},
        device=device,
    )
    assert world.world_version == WORLD_VERSION == "v3-world-1"
    world.reset(episode_seeds=torch.full((4,), seed))
    single = V3World(CONTRACT, 1, device=device)
    clean = single.reset(episode_seeds=torch.tensor([seed]))["vision"][0]
    s = world._state
    # Brightness noise is disabled even on the pixel-noise row. Stale slots
    # must never affect either eye, irrespective of their stored bit pattern.
    assert not world.noise["brightness_std"].any()
    s["eye_brightness"][:, 0].fill_(math.inf)
    s["eye_brightness"][:, 1].fill_(math.nan)
    s["eye_event"].fill_(event)
    s["eye_new"].fill_(True)
    z = world.draws.vision_noise(s["seed"][2:3], eye, s["eye_event"][2:3, eye], clean.shape[1])
    assert z[0, pixel].item() == pytest.approx(expected)
    world._render_vision(s)
    assert torch.isfinite(s["vision"]).all()
    assert (s["vision"].amax(-1) > 0).all()
    for row in (0, 1, 3):
        torch.testing.assert_close(s["vision"][row], clean, atol=0, rtol=0)
    noisy = clean[eye, pixel] + world.noise["image_noise_std"][2] * expected
    assert s["vision"][2, eye, pixel].item() == pytest.approx(noisy.clamp(0, 1).item())


def test_mixed_brightness_preserves_enabled_eye_and_ignores_inactive_draws():
    world = V3World(
        CONTRACT,
        2,
        ["normal", "noise"],
        scenario_configs={"noise": {"image_dropout": 0.0, "brightness_std": 0.25}},
    )
    world.reset(episode_seeds=torch.tensor([300, 300]))
    s = world._state
    s["eye_brightness"].zero_()
    s["eye_new"].fill_(True)
    world._render_vision(s)
    clean = s["vision"].clone()
    s["eye_brightness"][0].fill_(-math.inf)
    s["eye_brightness"][1, 0] = -4
    s["eye_new"].fill_(True)
    world._render_vision(s, torch.tensor([1, 0]))
    assert torch.equal(s["vision"][0], clean[0])
    assert torch.equal(s["vision"][1, 1], clean[1, 1])
    assert torch.any(s["vision"][1, 0] < clean[1, 0])


def test_pixel_draws_visit_only_noise_rows_and_partial_reset_preserves_others():
    world = V3World(CONTRACT, 4, SCENARIOS)
    with patch.object(world.draws, "vision_noise", wraps=world.draws.vision_noise) as draws:
        old = world.reset(episode_seeds=torch.arange(10, 14))
        mask = torch.tensor([False, False, True, False])
        new = world.reset(mask, torch.arange(20, 24))
    assert [call.args[0].tolist() for call in draws.call_args_list] == [[12], [12], [22], [22]]
    assert torch.equal(old["vision"][~mask], new["vision"][~mask])
    assert not torch.equal(old["vision"][mask], new["vision"][mask])


@pytest.mark.parametrize("device", ["cpu", GPU])
def test_mixed_auto_reset_renders_all_rows_even_past_graph_budget(device):
    names = SCENARIOS * 9
    world = V3World(
        CONTRACT,
        len(names),
        names,
        options={"episode_seconds": CONTRACT.control_dt, "subrays": 1},
        device=device,
    )
    assert world.reset_render_rows < len(names)
    world.reset()
    result = world.step(torch.zeros(len(names), 2, device=device))
    assert result.truncated.all()
    if device == "cuda":
        assert world.graph and world.fused
        assert isinstance(world._graph, torch.cuda.CUDAGraph)
        assert isinstance(world._reset_graph, torch.cuda.CUDAGraph)
    replay = world.reset(episode_seeds=world._state["seed"].clone())
    torch.testing.assert_close(result.obs, replay, rtol=0, atol=0)


def test_clock_tolerance_matches_both_ends_of_half_open_window():
    world = V3World(CONTRACT, 1, "occlusion")
    times = torch.tensor([[8 - 2e-9, 8 - 1e-13, 38 - 2e-9, 38 - 1e-13]], dtype=torch.float64)
    assert world._occluded(times).tolist() == [[False, True, True, False]]


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", GPU])
def test_occlusion_decision_and_rendering_cover_exactly_600_frames(device):
    # Hold a bright target in front of both eyes. Hide-target leaves the walls visible.
    world = DiagnosticWorld(
        CONTRACT,
        8,
        SCENARIOS * 2,
        options={
            "episode_seconds": 60,
            "target_speed_m_s": 0.0,
            "start_heading_offset_deg": 0.0,
            "start_lateral_offset_m": 0.0,
            "domain_randomization": False,
            "subrays": 1,
        },
        scenario_configs={"noise": {"image_dropout": 0.0}},
        device=device,
        wind={"capacity": 2},
    )
    seeds = torch.tensor([case[0] for case in PIXELS]).repeat_interleave(4)
    world.reset(episode_seeds=seeds)
    action = torch.zeros(8, 2, device=device)
    flags, truth, eyes, pixels, finite = [], [], [], [], []
    for step in range(1, 762):
        result = world.step(action)
        flags.append(result.info["occluded"])
        truth.append(result.final_privileged["occluded"])
        eyes.append(world._state["eye_blackout"].clone())
        image = result.obs["vision"]
        pixels.append(image.amax(-1))
        finite.append(torch.isfinite(image).all() & torch.isfinite(world._state["puff_xy"]).all())
        if step in (65, 713):
            assert (world._state["eye_event"] == (97 if step == 65 else 1069)).all()
    assert torch.stack(finite).all()
    expected = torch.zeros(761, 8, dtype=torch.bool)
    expected[159:759, [1, 5]] = True  # steps 160..759
    assert torch.equal(torch.stack(flags).cpu(), expected)
    assert torch.equal(torch.stack(truth).cpu(), expected)
    assert torch.equal(torch.stack(eyes).cpu(), expected[..., None].expand(-1, -1, 2))
    peaks = torch.stack(pixels).cpu()
    assert (peaks > 0).all()
    assert (peaks[:, [0, 3, 4, 7]] > 0.75).all()
    hidden = peaks[:, [1, 5]] < 0.75
    assert torch.equal(hidden, expected[:, [1, 5], None].expand(-1, -1, 2))
    assert (hidden.sum(0) == 600).all()


def test_float64_terminal_info_survives_reset():
    world = DiagnosticWorld(
        CONTRACT,
        1,
        "occlusion",
        options={
            "episode_seconds": CONTRACT.control_dt,
            "start_heading_offset_deg": 0.0,
            "start_lateral_offset_m": 0.0,
            "scenario_config": {"occlusion_start_s": 0.0, "occlusion_duration_s": 0.05},
        },
        dtype=torch.float64,
    )
    world.reset()
    result = world.step(torch.zeros(1, 2))
    assert result.truncated.item() and result.reward.item() > 0
    assert result.info["episode_return"].item() == pytest.approx(result.reward.item())
    assert result.info["episode_reacquisition_time_s"].item() == pytest.approx(0.0)
    assert world._state["return"].item() == 0
    assert torch.isnan(world._state["reacquired"]).all()


def test_wind_capacity_per_source_is_independent_of_conflict_rows():
    single = V3World(CONTRACT, 1, wind={"capacity": 2})
    mixed = V3World(CONTRACT, 2, ["normal", "conflict"], wind={"capacity": 2})
    for world in (single, mixed):
        world.reset(episode_seeds=torch.full((world.num_envs,), 101))
        for _ in range(8):
            world.step(torch.zeros(world.num_envs, 2))
    assert single._state["puff_seq"].tolist() == [[2, 3]]
    assert mixed._state["puff_seq"].tolist() == [[2, 3, -1, -1], [4, 5, 6, 7]]
    for field in ("puff_xy", "puff_age"):
        torch.testing.assert_close(single._state[field][0], mixed._state[field][0, :2])
    torch.testing.assert_close(single._state["odor"][0], mixed._state["odor"][0])


@pytest.mark.parametrize("wind", [False, True])
def test_emission_limit_per_integration_tick(wind):
    def make(hz):
        rate = {"emission_hz": hz}
        kwargs = {"wind": rate} if wind else {"options": {"plume_config": rate}}
        return V3World(CONTRACT, 2, ["normal", "conflict"], **kwargs)

    with pytest.raises(ValueError, match="emission_hz"):
        make(200.0)
    world = make(100.0)
    world.reset()
    world.step(torch.zeros(2, 2))
    assert world._state["emitted"].tolist() == [5, 10]
    assert (world._state["puff_seq"] >= 0).sum(1).tolist() == [5, 10]
