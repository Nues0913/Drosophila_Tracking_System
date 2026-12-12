"""Validate controls, frozen settings and exact training strata."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from scripts.v3.circuit_margin import FACTORS, masks, matched
from scripts.v3.circuit_noise import audit_round


def control(kl=32):
    return dict(
        step=96,
        audit={"neutral": {"eligible": True}},
        replay={"restoration_error": 0.0},
        identity=dict(
            fit=dict(chemical_factor=10, visible_kl=kl),
            refresh_every=48,
            data=["first", "second"],
        ),
    )


@pytest.mark.parametrize(("factor", "value"), FACTORS.items())
def test_only_one_preregistered_parameter_may_change(factor, value):
    original = control()
    new = deepcopy(original)
    new["identity"].update(reference=None, revision="later")
    new["identity"]["fit"].update({factor: value})
    state = dict(sampler=torch.arange(3))
    assert matched(original, new, state, state) == factor
    with pytest.raises(ValueError, match="sampler"):
        matched(original, new, state, dict(sampler=torch.arange(4)))
    new["identity"]["fit"].update(burn=32)
    with pytest.raises(ValueError, match="one factor"):
        matched(original, new, state, state)


def test_unregistered_control_and_different_data_fail():
    old = control(0)
    new = deepcopy(old)
    state = dict(sampler=torch.arange(3))
    new["identity"]["fit"].update(visible_huber=1)
    with pytest.raises(ValueError, match="turn precision"):
        matched(old, new, state, state)
    new["identity"]["data"].reverse()
    with pytest.raises(ValueError, match="history"):
        matched(old, new, state, state)


def test_all_real_observations_belong_to_one_world_and_scenario():
    cfg = dict(worlds=["wind"], scenarios=["normal", "occlusion", "noise", "conflict"])
    inputs = [dict(world="wind", episodes=[0, 1, 2, 3], counts=[1] * 4, motion_wander=[0] * 4)]
    data = dict(
        live=torch.ones(4, 6, dtype=torch.bool),
        row=torch.tensor([2, 0, 3, 1]),
        world=torch.zeros(4, dtype=torch.long),
        occluded=torch.zeros(4, 6, dtype=torch.bool),
    )
    data["live"][0, -1] = False
    data["occluded"][3, 2:4] = True
    groups = masks(data, inputs, cfg)
    assert groups["wind/noise/visible"].sum() == 5
    assert groups["wind/occlusion/hidden"].sum() == 2
    assert groups["all/visible"].sum() == 21
    data["occluded"][0, 1] = True
    with pytest.raises(ValueError, match="unexpected"):
        masks(data, inputs, cfg)


def test_disabled_pairs_report_exposure_but_no_gradient_mass(monkeypatch):
    monkeypatch.setattr("scripts.v3.circuit_noise.latents", lambda y, _: y)
    monkeypatch.setattr(
        "scripts.v3.circuit_noise.pair_mask",
        lambda data, *_args, **_kwargs: data["occluded"][:, 1:],
    )
    policy = SimpleNamespace(contract=None, encoder=SimpleNamespace(chemical_columns=None))
    world = dict(worlds=["wind"], scenarios=["normal", "occlusion", "noise", "conflict"])
    inputs = [dict(world="wind", episodes=list(range(4)), counts=[1] * 4, motion_wander=[0] * 4)]
    frame = torch.ones(4, 3, dtype=torch.bool)
    hidden = torch.zeros_like(frame)
    hidden[1] = True
    data = dict(
        row=torch.arange(4),
        live=frame,
        occluded=hidden,
        teacher=torch.zeros(4, 3, 2),
        code=torch.zeros(4, 3, 2),
        kinematics=torch.zeros(4, 3, 4),
        hits=torch.zeros_like(frame),
        odor_valid=frame,
    )
    fit = dict(seed=1, batch=12, burn=1, delay=1, pair_weight=0)
    g = torch.Generator().manual_seed(1)
    torch.randint(4, (12,), generator=g)
    card = dict(
        step=1,
        identity=dict(samples=12, fit=fit),
        history_fields=["pair_steps"],
        vectors="a",
    )
    state = dict(sampler=g.get_state(), history=[[0]])
    result = audit_round(policy, data, inputs, world, card, state)["by"]["wind/occlusion"]
    assert result["nll"]["mass"] > 0
    assert result["potential_pair_steps"] == 2
    assert result["pair"]["mass"] == result["pair"]["sampled_steps"] == 0
    state["history"][0][0] = 1
    with pytest.raises(ValueError, match="counts"):
        audit_round(policy, data, inputs, world, card, state)
