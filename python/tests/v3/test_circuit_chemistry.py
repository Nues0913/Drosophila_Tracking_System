"""Regression tests for raw evidence, two-dimensional latent loss and balanced rollback."""

from types import SimpleNamespace

import pytest
import torch
from flytrack_v3.chemistry import latents, pair_cost, pair_mask, present, propagation_mask, replay
from flytrack_v3.plasticity import Fit

from scripts.v3.circuit_fit import stratified

CONTRACT = SimpleNamespace(v_max=0.5, omega_max=1.5)


def batch(n=2, t=80):
    x = torch.ones(n, t, dtype=torch.bool)
    return {
        "live": x.clone(),
        "occluded": x.clone(),
        "odor_valid": x.clone(),
        "raw_odor": torch.full((n, t, 2), 0.002, dtype=torch.float64),
        "code": torch.full((n, t, 4), 0.5),
        "chemical": torch.full((n, t, 2), 0.7),
        "initial": torch.zeros(n, 2),
        "case": x.byte(),
        "case_pair": x.byte(),
        "teacher": torch.zeros(n, t, 2),
        "teacher_pair": torch.zeros(n, t, 2),
    }


def test_no_inference_of_presence_from_hill_response_even_after_full_adaptation():
    b = batch(7, 16)
    b["raw_odor"][0] = 0.0002  # C = K, Hill output 0.5 despite loss.
    b["raw_odor"][1] = 0.001  # strict comparison
    b["odor_valid"][2] = False
    b["case"][3] = 3
    b["case"][4] = 2
    b["case_pair"][5] = 2
    assert present(b["raw_odor"], b["odor_valid"]).any(1).tolist() == [False] * 3 + [True] * 4
    m = pair_mask(b, slice(1, 3), burn=0)
    assert m.sum(1).tolist() == [0] * 6 + [12]
    del b["raw_odor"]
    with pytest.raises(ValueError, match="recollect"):
        pair_mask(b, slice(1, 3), burn=0)


def test_delay_restarts_at_every_fork_and_interruption():
    eligible = torch.ones(1, 32, dtype=torch.bool)
    eligible[0, 6] = False
    active = propagation_mask(eligible)
    assert active[0].nonzero().flatten().tolist() == [4, 5, *range(11, 16), *range(20, 32)]
    with pytest.raises(ValueError):
        propagation_mask(eligible, delay=0)
    b = batch()
    b["live"][:, 64:] = False
    b["chemical"][:, :32] = b["code"][:, :32, 1:3]
    b["occluded"][:, 32:48] = False
    assert pair_mask(b, slice(1, 3), burn=16).sum().item() == 24


def test_latent_delta_gradients_survive_saturated_action_and_ignore_ineligible_steps():
    edge = latents(torch.tensor([[0.5, -1.5], [0.0, 1.5]]), CONTRACT)
    torch.testing.assert_close(edge, torch.tensor([[3.0, -3.0], [-3.0, 3.0]]), atol=1e-5, rtol=0)
    main = torch.full((1, 2, 2), 20.0, requires_grad=True)
    alt = torch.full_like(main, 20.0, requires_grad=True)
    wanted = torch.tensor([[[2.0, -3.0], [9.0, 10.0]]], requires_grad=True)
    mask = torch.tensor([[True, False]])
    value = pair_cost(main, alt, wanted, mask)
    assert value.item() == 13
    value.backward()
    torch.testing.assert_close(main.grad, torch.tensor([[[4.0, -6.0], [0.0, 0.0]]]))
    assert torch.equal(alt.grad, -main.grad)
    assert wanted.grad is None
    assert pair_cost(main, alt, wanted, ~torch.ones_like(mask)).item() == 0


def test_replay_forks_from_factual_voltage_and_never_exposes_labels():
    b = batch()
    b["occluded"][1] = False
    b["chemical"][:] = 2
    b["code"][:] = 1
    b["teacher_pair"][:, :, 0] = 0.5
    seen = []

    class Policy:
        encoder = SimpleNamespace(chemical_columns=slice(1, 3))
        contract = CONTRACT

        @staticmethod
        def forward_code(code, state, non_readout_activity=False):
            assert code.size(1) == 4 and (code[:, [0, 3]] == 1).all()
            assert non_readout_activity == torch.is_grad_enabled()
            seen.append((code.clone(), state.clone()))
            new = state + code[:, 1:3]
            return SimpleNamespace(
                central_state=new,
                dist=SimpleNamespace(mean=new),
                aux={"activity_sq": new.square().mean(-1)},
            )

    y, a, cost, m = replay(Policy(), b, 16, paired=True)
    assert y.shape == (2, 64, 2) and a.shape == (2, 64) and cost > 0
    assert m.sum(1).tolist() == [48, 0]
    assert all(len(state) == 2 for _, state in seen[:16])
    for i in (16, 32, 48, 64):
        assert seen[i][1].tolist() == [[float(i)] * 2] * 3
        assert seen[i + 1][1][-1, 0] == i + 2
    assert y[0, -1, 0] == 80


def test_rollback_probes_are_disjoint_and_cover_late_occlusion():
    b = batch(100)
    b["occluded"][:84] = False
    b["live"][-1] = False
    index, groups = stratified(b, 16)
    assert len(set(index.tolist())) == 16
    assert groups["visible"].sum() == groups["occluded"].sum() == 512
    assert index[:8].max() < 84 <= index[8:].min()
    assert 99 not in index
    b["occluded"][:] = False
    with pytest.raises(ValueError, match="visible and occluded"):
        stratified(b, 16)


def test_dagger_fit_rejects_hidden_pose_and_zero_burn_in():
    assert Fit().teacher == "paper" and Fit().row_cap == 0.0
    for args in (dict(teacher="pace"), dict(teacher="radial"), dict(burn=0), dict(activity=0)):
        with pytest.raises(ValueError):
            Fit(**args)
