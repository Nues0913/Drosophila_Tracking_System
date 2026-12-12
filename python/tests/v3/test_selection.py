from itertools import product

import pytest
import torch
from flytrack_v3.memory import INPUTS, MemoryHead

from scripts.v3.selection import GroupHead, ranking


def test_group_preserves_head_state_and_parent_logits():
    torch.manual_seed(0)
    heads = [MemoryHead(mode=m) for m in ("neural", "receptors")]
    x = torch.randn(19, 3, INPUTS)
    state = torch.randn(1, 19, 48)
    y, next_state = GroupHead(heads, 8)(x, state)
    for index, head in enumerate(heads):
        span = slice(8 * index, 8 * (index + 1))
        expected, s = head(x[span], state[:, span].contiguous())
        assert torch.equal(expected, y[span])
        assert torch.equal(s, next_state[:, span])
    assert torch.equal(y[16:], x[16:, :, :2])
    assert torch.equal(next_state[:, 16:], state[:, 16:])
    with pytest.raises(ValueError):
        GroupHead(heads, 20)(x, state)


@pytest.fixture
def selection():
    protocol = dict(
        variants=["VO3"],
        train_seeds=[1, 2],
        worlds=["wind"],
        motions=["wander"],
        scenarios=["normal", "occlusion"],
        noise_scale=0.75,
        selection_episodes_per_cell=5,
        source={"commit": "f" * 40},
        episode_seeds={"selection": 10000, "stride": 100},
        selection={"normal_max_drop": 0.02},
        success_rule={"fraction": 0.8},
    )
    rows = []
    hashes = {}
    for seed, stage, scenario, ep in product([1, 2], [0, 1, 2], protocol["scenarios"], range(5)):
        if stage == 0 and scenario != "normal":
            continue
        hashes[seed, stage] = f"{seed}{stage}" * 32
        rows.append(
            dict(
                run_id="selection",
                analysis="main",
                commit="f" * 40,
                train_seed=seed,
                stage=stage,
                scenario=scenario,
                episode_seed=10000 + seed * 100 + ep,
                world="wind",
                motion="wander",
                noise_scale=None,
                variant="VO3" if stage else "VO2",
                success=True,
                tracking_fraction=0.84,
                steps=1200,
                collision=False,
                contact="none",
                artifact_sha256=hashes[seed, stage],
            )
        )
    return rows, "VO3", protocol, hashes, {1: 21026, 2: 21026}


def test_selection_uses_only_complete_validation_rows(selection):
    rows, *rest = selection
    for bad in (
        rows[1:],
        rows + rows[:1],
        [{**rows[0], "run_id": "formal"}, *rows[1:]],
        [{**rows[0], "success": False}, *rows[1:]],
    ):
        with pytest.raises(ValueError):
            ranking(bad, *rest)


def test_selection_ties_guard_and_no_winner(selection):
    rows, *rest = selection
    assert ranking(*selection)["selected"] == 1
    a, b = [
        next(r for r in rows if r["stage"] == stage and r["scenario"] == "normal")
        for stage in (1, 2)
    ]
    c = next(r for r in rows if r["stage"] == 2 and r["scenario"] == "occlusion")
    c.update(success=False, collision=True, contact="wall", steps=10, tracking_fraction=0.25)
    a.update(success=False, tracking_fraction=0.1)
    assert ranking(rows, *rest)["selected"] == 2
    b.update(success=False, tracking_fraction=0.5)
    assert ranking(rows, *rest)["selected"] is None
