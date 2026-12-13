"""Controls for the secondary offline reflection analysis."""

import numpy as np
import pytest
import torch

from scripts.v3.cue_study import alter
from scripts.v3.cue_swap import check_mirror, decompose, reflect


def test_matched_backend_enters_inference_before_opening_any_weights(monkeypatch):
    from types import SimpleNamespace

    from scripts.v3 import cue_swap

    monkeypatch.setattr(cue_swap, "measure_cohort", lambda args: torch.is_grad_enabled())
    with torch.enable_grad():
        assert cue_swap.run(SimpleNamespace(device="cuda")) is False
        assert torch.is_grad_enabled()


def test_exchange_raw_signals_without_changing_other_modality():
    a = torch.tensor([[1.0, 2.0], [3.0, 5.0]]).repeat(7, 1)
    b = torch.tensor([[-0.5, 0.7], [-0.9, 0.2]]).repeat(7, 1)
    obs = dict(odor=a.clone(), wind=b.clone(), valid=torch.ones(14, 4))
    original = alter(obs, 2)
    result = reflect(obs, 2)
    for k in obs:
        assert torch.equal(result[k][:10], original[k][:10])
    assert torch.equal(obs["odor"], a) and torch.equal(obs["wind"], b)
    assert torch.equal(result["odor"][10:12], a[:2].flip(1))
    assert torch.equal(result["wind"][10:12], b[:2])
    assert torch.equal(result["odor"][12:], a[:2])
    assert torch.equal(result["wind"][12:], b[:2].flip(1))
    assert torch.equal(result["valid"], obs["valid"])


def test_exchange_checks_all_six_receptor_channels():
    x = np.arange(2 * 7 * 6).reshape(2, 7, 6)
    x[:, 5] = x[:, 0][:, [2, 3, 0, 1, 4, 5]]
    x[:, 6] = x[:, 0][:, [0, 1, 2, 3, 5, 4]]
    check_mirror(x)
    x[1, 5, 5] += 1
    with pytest.raises(AssertionError):
        check_mirror(x)


def test_reflection_reverses_only_odd_response():
    u, v, m = np.array([[0.1, 2.0], [0.2, -3.0], [0.12, 0.25]])
    forward = decompose(u, v, m)
    reverse = decompose(v, u, m)
    np.testing.assert_allclose(forward["effect"], forward["odd"] + forward["rest"])
    np.testing.assert_allclose(forward["odd"], -reverse["odd"])
    np.testing.assert_allclose(forward["rest"], reverse["rest"])
    np.testing.assert_allclose(forward["effect"], u - m)
