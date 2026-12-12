import json
from contextlib import contextmanager

import pytest
import torch
from flytrack_v3.train import sha256

from scripts.v3 import bundles
from scripts.v3.evaluate import protocol_files
from scripts.v3.registry import write_new


def example(folder):
    folder.mkdir(exist_ok=True)
    base = folder / "base"
    base.mkdir()
    for key in (
        "weights.pt",
        "frontend.npz",
        "input_norm.npz",
        "sensor_contract.json",
        "graph.npz",
        "model_card.json",
    ):
        (base / key).write_bytes(key.encode())
    (base / "SHA256SUMS").write_text(
        "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(base.iterdir()))
    )
    parent = sha256(base / "SHA256SUMS")
    head = folder / "readout"
    head.mkdir()
    (head / "head.pt").write_bytes(b"policy")
    weight = sha256(head / "head.pt")
    write_new(
        head / "model_card.json", dict(weights=weight, settings=dict(backbone=parent, seed=4101))
    )
    write_new(
        folder / "model_card.json",
        dict(
            spec_version="v3",
            variant="VO3",
            readout="memory",
            base_manifest=parent,
            head_card=sha256(head / "model_card.json"),
            trainable_parameters=21026,
            provenance=dict(train_seed=1, readout_seed=4101),
        ),
    )
    (folder / "SHA256SUMS").write_text(sha256(folder / "model_card.json") + "  model_card.json\n")
    return [parent, weight]


def test_deployment_subset_and_checksum(tmp_path):
    cfg, _ = protocol_files()
    order = bundles.actor_list(cfg)
    assert len(set(order)) == len(order) == 30
    assert order[:2] == bundles.actor_list(cfg, True) == [("VO3", 1), ("V3", 1)]
    ids = example(tmp_path)
    files = bundles.verify_identity(tmp_path, "VO3", 1, ids, cfg)
    assert len(files) == 11
    for wrong in (["a" * 64, ids[1]], [ids[0], "b" * 64]):
        with pytest.raises(ValueError):
            bundles.verify_identity(tmp_path, "VO3", 1, wrong, cfg)
    with pytest.raises(ValueError):
        bundles.verify_identity(tmp_path, "VO3", 2, ids, cfg)
    secret = tmp_path / "readout/checkpoint.pt"
    secret.write_bytes(b"not for deployment")
    with pytest.raises(ValueError, match="unexpected deployment"):
        bundles.verify_identity(tmp_path, "VO3", 1, ids, cfg)
    secret.unlink()
    (tmp_path / "base/weights.pt").write_text("different")
    with pytest.raises(ValueError, match="base files"):
        bundles.verify_identity(tmp_path, "VO3", 1, ids, cfg)


def test_runtime_parity_includes_reset_and_excludes_absent_wind(monkeypatch):
    from types import SimpleNamespace

    depth = 0

    @contextmanager
    def context(path):
        nonlocal depth
        depth += 1
        yield
        depth -= 1

    class Fake:
        policy = head = None

        def initial_state(self, *args):
            assert depth == 1
            return (None, torch.zeros(1, 1), torch.zeros(1, 1))

        def __call__(self, obs, state):
            assert depth == 1 and ("wind" in obs) == (obs["valid"].shape[1] == 4)
            return torch.zeros(1, 2), state, None

    class Actor:
        def __init__(self, *args):
            pass

        def reset(self, *args):
            assert depth == 1
            self.sensory, self.central, self.hidden = Fake().initial_state()

        def act(self, obs, _):
            assert depth == 1 and "wind" in obs and obs["valid"].shape[1] == 4
            return torch.zeros(1, 2)

    monkeypatch.setattr(
        bundles, "load_bundle", lambda f: (Fake(), SimpleNamespace(n_ommatidia=3), {})
    )
    monkeypatch.setattr(bundles, "MemoryActor", Actor)
    monkeypatch.setattr(bundles, "NarrowInference", context)
    data = bundles.parity("unused", narrow="test", steps=4)
    assert set(data) == {"wind", "v1compat"}
    assert json.loads(json.dumps(data))["wind"]["max_error"] == 0 and depth == 0
