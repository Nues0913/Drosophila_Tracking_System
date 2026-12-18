"""Selection is closed. Check the exact cross-seed training hand-offs on CPU."""

import json
from pathlib import Path

import pytest

from scripts.v3 import circuit_dev
from scripts.v3.circuit_gate import collection_manifest
from scripts.v3.circuit_ppo import configure_reward, parameters
from scripts.v3.fixed_train import STEPS, Trial, pack, registration


def trial(v, seed=2, main=None):
    return Trial(Path("evidence"), Path("base"), "3" * 40, v, seed, main)


@pytest.mark.parametrize("seed", [2, 3, 4, 5])
def test_fixed_main(seed):
    spec = registration()
    task = trial("VO2", seed)
    for resume in (None, *STEPS[:-1]):
        args = task.ppo_args(resume)
        cfg = configure_reward(parameters(args.envs, args.updates), args)
        assert cfg["wave2"]["arm"] == "conflict"
        assert cfg["total_env_steps"] == spec["training"]["steps"]
        assert args.anchor == "vo2" and args.match_main is None
        assert args.expect_recipe == "conflict" and args.seed == seed
        assert args.probes == [task.root / "c4wind", task.root / "c4puff"]
        assert len(args.collections) == 8 and len(args.prior_rounds) == 3
        assert args.start == task.root / "dag4/96"
        assert args.until == (20 if resume is None else None)
        assert args.resume == (task.root / f"ppo/{resume}" if resume else None)
        assert args.every == 96


@pytest.mark.parametrize("parent", ["RW2", "ER2"])
def test_fixed_control(parent):
    task = trial(parent, 1, Path("verified"))
    args = task.ppo_args(None)
    assert args.anchor == "structural-parent" and args.match_main == task.main
    assert args.expect_recipe == "conflict" and args.wave2 is None
    assert args.parent == parent and args.seed == 1


@pytest.mark.parametrize(
    "v,seed,main",
    [
        ("VO2", 1, None),
        ("VO2", 6, None),
        ("VO2", 2, Path("other")),
        ("RW2", 2, None),
        ("ER2", 3, None),
        ("GRU2", 2, None),
        ("B", 2, None),
        ("V2", 4, None),
        ("O2", 4, None),
    ],
)
def test_fixed_cannot_skip_or_replace(v, seed, main):
    with pytest.raises(ValueError):
        trial(v, seed, main)


def test_commands(monkeypatch, tmp_path):
    task = Trial(tmp_path, tmp_path / "models", "d" * 40, "VO2", 5)
    commands = []

    def record(args):
        cmd = circuit_dev.arguments(args)
        commands.append(cmd)
        folder = cmd.out
        if cmd.phase == "collect":
            folder.mkdir()
            (folder / "manifest.json").write_text(
                json.dumps(
                    {"sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}
                )
            )
            (folder / "data.pt").touch()
        if cmd.phase == "fit":
            d = folder / "96"
            d.mkdir(parents=True)
            (d / "model_card.json").write_text(
                json.dumps(
                    {"audit": {"neutral": {"eligible": True}}, "step": 96, "dynamics": "test"}
                )
            )

    monkeypatch.setattr(circuit_dev, "main", record)
    task.collect_fit()
    assert len(commands) == 12
    for i in range(4):
        wind, puff, fit = commands[3 * i : 3 * i + 3]
        assert [wind.world, puff.world] == ["wind", "v1compat"]
        assert wind.demo == puff.demo == [1, 0.5, 0.25, 0][i]
        assert wind.offset == puff.offset == 11000 + i * 1000
        assert fit.overlap and fit.learner_seed == 6205 and fit.learner_burn == 16
        assert len(fit.data) == 2 * (i + 1)
        assert wind.vectors == puff.vectors == fit.start == (task.rounds[i - 1] if i else None)
    for path in task.collections:
        collection_manifest(path)
    with pytest.raises(FileExistsError):
        pack(task.root, task.collections[0], [task.root / "c1wind/manifest.json"])
