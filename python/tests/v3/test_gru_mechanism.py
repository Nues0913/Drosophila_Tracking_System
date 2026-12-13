"""Guards for the isolated comparison. No production policy or checkpoint needed."""

from types import SimpleNamespace

import pytest
import torch
from flytrack_v2.interfaces import reset_rows

from scripts.v3.gru_mechanism import ARMS, LENGTHS, Experiment, Windows, grid, replace_commands


class Counter:
    """Simple contractive recurrence with non-zero settled reference."""

    log_std = torch.zeros(2)
    variant = "GRU2"
    contract = SimpleNamespace(antenna_angle_deg=45)

    def initial_central_state(self, n, device):
        return torch.full((n, 2), 0.11, device=device)

    def forward_code(self, code, h):
        x = 0.98 * h + code
        return SimpleNamespace(central_state=x, dist=SimpleNamespace(mode=lambda: x))


def test_history_windows_equal_independent_replay_and_restart():
    p = Counter()
    rng = torch.Generator().manual_seed(211)
    sequence = torch.randn(85, len(LENGTHS), 3, 2, generator=rng)
    masks = torch.zeros(sequence.shape[:-1], dtype=torch.bool)
    masks[72, :, 2] = True
    masks[84, ::2, 0] = True
    w = Windows(p, 3)
    for x, restart in zip(sequence, masks, strict=True):
        results = w.advance(x, restart)
    for i, k in enumerate(LENGTHS.values()):
        init = p.initial_central_state(3, "cpu")
        h = init
        for code, m in zip(sequence[-k:, i], masks[-k:, i], strict=True):
            h = p.forward_code(code, reset_rows(h, init, m)).central_state
        torch.testing.assert_close(h, results[i], rtol=0, atol=0)


@pytest.mark.parametrize("kind", ARMS)
def test_interventions_keep_the_other_action_and_never_modify_input(kind):
    keys = ARMS[kind]
    full = torch.rand(len(keys), 3, 2)
    prev = full.clone()
    replacements = [torch.full((3, 2), -i - 1.0) for i in range(len(LENGTHS))]
    acted = replace_commands(full, replacements if kind == "GRU2" else None)
    assert torch.equal(full, prev)
    for i, key in enumerate(keys):
        expected = full[i].clone()
        if key == "fixed_speed":
            expected[:, 0] = 0.2
        if key in LENGTHS:
            values = replacements[list(LENGTHS).index(key)]
            if key == "turn_h1":
                expected[:, 1] = values[:, 1]
            elif key == "speed_h1":
                expected[:, 0] = values[:, 0]
            else:
                expected = values
        assert torch.equal(acted[i], expected)


def test_sensory_interventions_are_disjoint():
    p = Counter()
    a = Experiment(p, 2)
    obs = {"odor": torch.tensor([[0.1, 0.4]] * 24), "wind": torch.tensor([[0.2, 0.2]] * 24)}
    result = a.transform(obs)
    for field, key in (("odor", "swap_odor"), ("wind", "rotate_wind")):
        i = 2 * ARMS["GRU2"].index(key)
        assert torch.equal(
            torch.where((result[field] != obs[field]).any(-1))[0], torch.arange(i, i + 2)
        )
    assert torch.equal(result["odor"].sum(1), obs["odor"].sum(1))


def test_seed_registry_is_disjoint_and_smoke_is_excluded():
    used = set()
    for seed in range(1, 6):
        for motion in ("wander", "curved"):
            for smoke in (True, False):
                ids, labels = grid(seed, motion, smoke)
                assert len(ids) == len(labels) == (2 if smoke else 32)
                assert labels.count("occlusion") == labels.count("normal")
                assert not used.intersection(ids)
                used.update(ids)
