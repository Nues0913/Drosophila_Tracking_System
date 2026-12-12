import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from flytrack_v3.train import sha256

from scripts.v3.worker_replay import DISCRETE, differences, with_replay, write_script


def test_categorical_and_continuous_replay_differences_are_separate():
    row = dict.fromkeys(DISCRETE, 0)
    row.update(tracked_bits="ff", mean_distance_m=1.0, onset_xy=[0, 0])
    shifted = dict(row, mean_distance_m=1.125, onset_xy=[0.3, 0.4])
    result = differences([row], [shifted])
    assert result["same_identity_outcomes_tracking"]
    assert result["max_abs"] == {"mean_distance_m": 0.125}
    assert result["max_onset_difference_m"] == 0.5
    for key in ("tracked_bits", "collision", "contact", "commit", "episode_seed"):
        different = dict(shifted)
        different[key] = "changed"
        check = differences([row], [different])
        assert not check["same_identity_outcomes_tracking"]
        assert check["differing_rows"][key] == 1
    with pytest.raises(ValueError, match="incomplete"):
        differences([row], [])
    with pytest.raises(ValueError, match="schema"):
        differences([row], [dict(row, extra=0)])
    with pytest.raises(ValueError, match="identity"):
        differences([{}], [{}])


def test_optional_replay_keeps_unselected_head_outside_the_study(tmp_path):
    (tmp_path / "episodes.jsonl").write_text("local reference")

    def check(key):
        n = int(key[-1])
        assert key == f"fit-VO3-s1-stage{n}"
        info = dict(
            variant="VO3", seed=1, stage=n, step=2400 if n == 1 else 3840, checkpoint=str(n) * 64
        )
        return Path(f"fit/VO3/s1/stage{n}"), dict(progress=info)

    db = SimpleNamespace(require=lambda *args: tmp_path, check=check)
    initial = dict(units={"fit-VO3-s1-stage2": False}, checkpoints={}, sealed=True)
    plan = with_replay(db, initial)
    assert len(plan["units"]) == len(plan["checkpoints"]) == 2
    assert len(initial["units"]) == 1 and initial["checkpoints"] == {}
    assert plan["replay_reference"] == sha256(tmp_path / "episodes.jsonl")
    assert with_replay(db, plan) == plan
    assert "selection" not in plan["units"]
    plan["checkpoints"]["fit/VO3/s1/stage1/2400/checkpoint.pt"] = "0" * 64
    with pytest.raises(ValueError, match="different recovery"):
        with_replay(db, plan)
    path = tmp_path / "replay.py"
    assert write_script(path, "flight1", "replay1", "a" * 64) == sha256(path)
    source = path.read_text()
    ast.parse(source)
    assert "paired_selection(" in source and "study.choose(" not in source
    assert "rclone" not in source and "scripts.v3.recovery" not in source
    with pytest.raises(FileExistsError):
        write_script(path, "flight1", "replay1", "b" * 64)
