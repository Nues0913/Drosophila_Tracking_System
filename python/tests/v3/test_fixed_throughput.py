"""Reject mismatched device, timing intervals and PPO configurations."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from flytrack_train.recovery import Recovery

from scripts.v3 import fixed_throughput as target


def test_complete_runs_have_their_own_formal_batches(tmp_path):
    cfg = target.ppo_config(6, tmp_path / "ppo_6")
    assert cfg["train"]["total_steps"] == 6 * 2048
    assert cfg["train"]["num_envs"] * cfg["train"]["rollout_steps"] == 2048
    ref = target.reference_bench.config_v2()
    assert ref["updates"] == 4 and ref["rows"] == 1024 and ref["micro_batch"] == 128
    setup = target.Trial(tmp_path, tmp_path / "models", target.REVISION, "VO2", target.SEED)
    args = setup.ppo_args(288)
    assert args.updates == 306 and args.every == 96 and args.until is None
    assert args.resume == tmp_path / "ppo" / "288"
    assert args.envs == 256 and args.wave2 == "conflict"


def test_v1_timing_reads_the_checkpoint_written_by_the_original_trainer(tmp_path, monkeypatch):
    digests = []

    def simulate(args, *, check, cwd):
        assert check and cwd == target.ROOT
        cfg = yaml.safe_load(Path(args[args.index("--config") + 1]).read_text())
        steps = cfg["train"]["total_steps"]
        recovery = Recovery(Path(cfg["output"]), {}, "ppo", 0)
        recovery.save(np.random.default_rng(0), environment_steps=steps)
        recovery.progress(force=True, phase="complete", environment_steps=steps)
        digests.append(target.file_sha256(recovery.path))
        target.write_new(Path(args[3]), {"peak_mib": 512})

    monkeypatch.setattr(target, "subprocess", SimpleNamespace(run=simulate))
    monkeypatch.setattr(target, "time", SimpleNamespace(monotonic=iter((0, 2, 3, 9)).__next__))
    result = target.bench_v1(tmp_path)
    assert len(digests) == 2
    assert [row["checkpoint"] for row in result["samples"]] == digests
    assert result["steps_per_s"] == 2048


def timings():
    rows = {}
    for name, n in (("v1", 8192), ("v2", 4 * 32768), ("v3", 18 * 32768)):
        rate = 2048 if name == "v1" else 4096
        rows[name] = dict(
            mode=name,
            device=target.DEVICE,
            device_id="one",
            torch="2.9.1+cu126",
            exclusive=True,
            tf32=False,
            peak_mib=512,
            steps=n,
            seconds=n / rate,
            steps_per_s=rate,
        )
    rows["v1"]["samples"] = [
        dict(updates=2, steps=4096, seconds=3),
        dict(updates=6, steps=12288, seconds=7),
    ]
    rows["v3"].update(
        revision=target.REVISION,
        seed=4,
        start=288,
        end=306,
        inclusive_steps_per_s=3072,
        wall_seconds=192,
    )
    return rows


def test_same_device_and_whole_updates():
    source = timings()
    result = target.summary(source)
    assert result["passed"] and not result["stretch"]
    assert result["ratios"] == {"v1": 2.0, "v2": 1.0}
    assert result["wall_ratio"] == 1.5
    for name, key, value in (
        ("v2", "device_id", "two"),
        ("v1", "tf32", True),
        ("v3", "start", 289),
        ("v3", "steps", 100),
        ("v3", "exclusive", False),
        ("v1", "seconds", float("nan")),
        ("v3", "inclusive_steps_per_s", 5000),
    ):
        broken = deepcopy(source)
        broken[name][key] = value
        with pytest.raises(ValueError):
            target.summary(broken)
    source["v1"]["samples"][-1]["seconds"] = 1
    with pytest.raises(ValueError, match="nonpositive"):
        target.summary(source)
