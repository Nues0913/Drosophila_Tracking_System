import os
import subprocess
import zipfile
from types import SimpleNamespace

import pytest

from scripts.v3.flight_runtime import PROTOCOL, Runtime, digest, install_input
from scripts.v3.registry import ROOT


def test_recovery_install_checks_every_member(tmp_path):
    archive = tmp_path / "models.zip"
    output = tmp_path / "restored"
    with zipfile.ZipFile(archive, "w") as z:
        z.comment = b"source"
        z.writestr("sub/input", b"123")
    sha = digest(archive)
    with pytest.raises(ValueError, match="digest"):
        install_input(archive, output, "unknown")
    with pytest.raises(ValueError, match="commit"):
        install_input(archive, output, sha, "old")
    assert not output.exists()
    assert install_input(archive, output, sha, "source") == 1
    assert install_input(archive, output, sha, "source") == 1
    (output / "sub/input").write_bytes(b"124")
    with pytest.raises(ValueError, match="changed"):
        install_input(archive, output, sha, "source")
    assert (output / "sub/input").read_bytes() == b"124"
    (output / "extra").write_bytes(b"124")
    with pytest.raises(ValueError, match="contents"):
        install_input(archive, output, sha, "source")


@pytest.mark.parametrize("name", ["../input", "/input", "x\\y", "x//y"])
def test_invalid_input_member(tmp_path, name):
    archive = tmp_path / "models.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(name, b"12")
    with pytest.raises(ValueError, match="member"):
        install_input(archive, tmp_path / "out", digest(archive))


def test_recovery_control_has_no_implicit_jobs_or_changes(tmp_path, monkeypatch):
    assert digest(ROOT / "configs/v3/evaluation_protocol.yaml") == PROTOCOL
    rt = Runtime(tmp_path)
    assert not any(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="verified"):
        rt.job("worker", "transfer")
    rt.ready = True
    rt.logs.mkdir()
    with pytest.raises(ValueError, match="seal"):
        rt.job("worker", "evaluate")
    with pytest.raises(ValueError, match="name"):
        rt.job("../parent", "transfer")
    with pytest.raises(ValueError, match="variants"):
        rt.job("worker", "transfer", [])
    calls = []

    def stub(argv, **kw):
        calls.append((argv, kw["cwd"], kw["env"]["OMP_NUM_THREADS"], kw["stdout"].name))
        return SimpleNamespace(pid=15, poll=lambda: None)

    monkeypatch.setattr(subprocess, "Popen", stub)
    rt.job("worker", "transfer", ["RW3"])
    assert calls[0][0][-4:] == ["--expected", PROTOCOL, "--variants", "RW3"]
    assert calls[0][1:] == (rt.source, "1", os.fspath(rt.logs / "worker.log"))
    with pytest.raises(RuntimeError, match="concurrent"):
        rt.job("worker2", "transfer")
    rt.current = None
    with pytest.raises(FileExistsError):
        rt.job("worker", "transfer")
    assert len(calls) == 1
