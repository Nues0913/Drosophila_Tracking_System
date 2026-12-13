"""Retired entry points must fail before configuration, device or artifact access."""

import inspect
import subprocess
import sys

import pytest
from flytrack_v3.distill import joint_data
from flytrack_v3.learn import sequence_data
from flytrack_v3.train import sha256, training_data

from python.tests.v3.r1_audit import r1_record
from scripts.v3 import (
    collect_memory,
    evaluate,
    pilot,
    selection,
    study,
    train,
    train_joint,
    train_memory,
)
from scripts.v3.flight_runtime import PROTOCOL
from scripts.v3.recovery import continue_transfer
from scripts.v3.worker_replay import replay_worker

WITHDRAWN = "R1.*withdrawn.*GRU"


@pytest.mark.parametrize("expected", [None, PROTOCOL, "wrong"])
def test_protocol_and_collectors_do_not_depend_on_expected(tmp_path, expected):
    cfg = dict(r1_record(), status="frozen")
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        evaluate.protocol_files(expected)
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        collect_memory.gather(None, tmp_path, "wind", 0, [1] * 4, expected=expected)
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        sequence_data([tmp_path], cfg, expected)
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        joint_data([tmp_path], cfg, expected, "joint")
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        training_data([tmp_path], cfg, expected, "r1")
    assert not any(tmp_path.iterdir())


def test_protocol_rejects_current_digest_and_omission():
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        evaluate.protocol_files()
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        evaluate.protocol_files(sha256(evaluate.CONFIG))


@pytest.mark.parametrize("split", ["development", "selection", "formal"])
def test_forged_protocol_cannot_reactivate_evaluation(monkeypatch, tmp_path, split):
    cfg = dict(r1_record(), status="frozen")
    monkeypatch.setattr(evaluate, "protocol_files", lambda expected: (cfg, {}))
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        evaluate.cell(
            artifact=tmp_path,
            head=tmp_path,
            variant="VO3",
            seed=1,
            world="wind",
            motion="curved",
            split=split,
            device="cpu",
            out=tmp_path / "out",
        )
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        evaluate.load_actor(tmp_path, tmp_path, "VO3", 1, "cpu", cfg, {})
    assert not any(tmp_path.iterdir())


def test_forged_protocol_cannot_start_selection_or_study(monkeypatch, tmp_path):
    for module in (selection, study):
        monkeypatch.setattr(module, "protocol_files", lambda expected: (r1_record(), {}))
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        study.Study(tmp_path, None, None, PROTOCOL)
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        selection.paired_selection(None, [], "VO3", 1, "wind", "curved", tmp_path, None)
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        pilot.run(None)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("worker", [continue_transfer, replay_worker])
def test_detached_worker_refuses_even_outside_this_checkout(worker):
    # Recovery copies each function into its own script in the archived checkout.
    namespace = {}
    exec(inspect.getsource(worker), namespace)
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        namespace[worker.__name__](None, None, None)


@pytest.mark.parametrize("module", [train_memory, train_joint, train, evaluate, pilot])
def test_cli_rejects_before_parsing_options(module):
    with pytest.raises(RuntimeError, match=WITHDRAWN):
        module.main()


@pytest.mark.parametrize("entry", ["train_memory", "evaluate"])
def test_withdrawn_cli_process(tmp_path, entry):
    argv = ["--jobs", "missing.json"]
    if entry == "train_memory":
        argv = ["--data", "missing", "--out", "out", "--seed", "1", "--resume"]
    command = [sys.executable, str(evaluate.ROOT / f"scripts/v3/{entry}.py"), *argv]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert "RuntimeError: R1 is permanently withdrawn" in result.stderr
    assert not any(tmp_path.iterdir())
