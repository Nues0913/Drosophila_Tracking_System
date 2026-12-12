import math
from itertools import product

import pytest
import yaml
from flytrack_v3.assessment import attribution, speed_test, validate_trace

from scripts.v3.evaluate import CONFIG


@pytest.fixture
def cfg():
    options = yaml.safe_load(CONFIG.read_text())
    options["episodes_per_cell"] = 2
    options["statistics"]["bootstrap_resamples"] = 150
    return options


def test_packed_trace_recounts_phases_and_padding(cfg):
    row = dict(
        scenario="occlusion",
        end_s=60.0,
        steps=1200,
        success=True,
        collision=False,
        contact="none",
        contact_phase=None,
        survived_occlusion=True,
        fixed_window_tracking=1.0,
        n=1199,
        aligned_n=1198,
        sxx=4.0,
        aligned_sxx=3.8,
        tracking_fraction=1.0,
        tracked_bits="ff" * 150,
    )
    for part, n in zip(("before", "during", "gap", "after"), (160, 599, 0, 441), strict=True):
        row[part + "_steps"] = n
        row[part + "_tracking_fraction"] = 1.0 if n else None
    assert validate_trace(row, cfg) == 1200
    for changes in (
        dict(tracked_bits="ff" * 149 + "7f"),
        dict(success=False),
        dict(during_steps=600),
        dict(fixed_window_tracking=0.9),
        dict(sxx=math.nan),
        dict(contact_phase="before"),
        dict(aligned_n=1201),
    ):
        with pytest.raises(ValueError):
            validate_trace({**row, **changes}, cfg)


@pytest.fixture
def pairs(cfg):
    rows = []
    for world, motion, seed, i in product(
        cfg["worlds"], cfg["motions"], cfg["train_seeds"], range(2)
    ):
        first = cfg["episode_seeds"]["formal"] + seed * cfg["episode_seeds"]["stride"]
        base = dict(
            world=world,
            motion=motion,
            train_seed=seed,
            variant="VO3",
            episode_seed=first + i,
            artifact_sha256=f"{seed}" * 64,
        )
        for name in ("main", "speed_clamp"):
            rows.append(
                dict(
                    base,
                    analysis=name,
                    scenario="normal",
                    success=name == "main" or seed == i,
                    sxx=1,
                    sxy=-0.2,
                    aligned_sxx=2,
                    aligned_sxy=0.75,
                )
            )
        if world == "wind":
            for name in ("main", "odor_swap", "wind_rotate"):
                value = 1 if name == "main" else (seed * 0.02 if name == "odor_swap" else 1)
                rows.append(
                    dict(
                        base,
                        analysis=name,
                        scenario="occlusion",
                        onset_xy=[0.0, 0.0],
                        during_steps=599,
                        during_tracking_fraction=value,
                        fixed_window_tracking=value,
                    )
                )
    return rows


def test_attribution_rejects_unpaired_and_misaligned_rows(cfg, pairs):
    result = attribution(pairs, cfg, "VO3", True)
    assert result["eligible"] and result["meets_gate"]
    assert result["tests"]["odor_swap"]["significant"]
    assert not result["tests"]["wind_rotate"]["significant"]
    assert not attribution(pairs, cfg, "VO3", False)["meets_gate"]
    with pytest.raises(ValueError):
        attribution(pairs + [pairs[-1]], cfg, "VO3", True)
    ablated = next(r for r in pairs if r["analysis"] == "odor_swap")
    for value in ([0.01001, 0.0], None):
        ablated["onset_xy"] = value
        failure = attribution(pairs, cfg, "VO3", True)
        assert not failure["eligible"] and not failure["meets_gate"] and not failure["tests"]


def test_speed_uses_aligned_slope_and_every_registered_pair(cfg, pairs):
    result = speed_test(pairs, cfg)
    assert result["meets_gate"] and result["positive"] == 5
    assert result["samples"][1]["all_steps"] < 0 and result["samples"][1]["aligned"] == 0.375
    for r in pairs:
        if r["train_seed"] <= 2:
            r["aligned_sxy"] = -1
    assert not speed_test(pairs, cfg)["meets_gate"]
    with pytest.raises(ValueError):
        speed_test(pairs[1:], cfg)
