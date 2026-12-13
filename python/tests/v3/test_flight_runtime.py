import hashlib
import subprocess
import zipfile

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
    cfg = ROOT / "configs/v3/evaluation_protocol.yaml"
    original = cfg.read_bytes().replace(b"status: withdrawn", b"status: frozen")
    assert hashlib.sha256(original).hexdigest() == PROTOCOL != digest(cfg)
    rt = Runtime(tmp_path)

    def no_job(*args, **kwargs):
        pytest.fail("attempted to start a withdrawn worker")

    monkeypatch.setattr(subprocess, "Popen", no_job)
    with pytest.raises(RuntimeError, match="R1.*withdrawn"):
        rt.prepare()
    for ready in (False, True):
        rt.ready = ready
        for phase in ("transfer", "fit", "choose", "seal", "evaluate", "audit"):
            with pytest.raises(RuntimeError, match="R1.*withdrawn"):
                rt.job("worker", phase)
        for name, variants in (("../parent", None), ("worker", []), ("worker", ["RW3"])):
            with pytest.raises(RuntimeError, match="R1.*withdrawn"):
                rt.job(name, "transfer", variants)
    assert not any(tmp_path.iterdir())
