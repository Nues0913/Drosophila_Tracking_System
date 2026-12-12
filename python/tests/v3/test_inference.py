import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from flytrack_v3.narrow import NarrowInference
from flytrack_v3.replay import ReplayActor


def test_replay_is_cuda_only():
    with pytest.raises(ValueError, match="CUDA"):
        ReplayActor(None).reset(2, "cpu")


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    if os.environ.get("FLYTRACK_TEST_NARROW"):
        return Path(os.environ["FLYTRACK_TEST_NARROW"])
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("narrow CPU kernel requires a C compiler or FLYTRACK_TEST_NARROW")
    out = tmp_path_factory.mktemp("narrow") / "narrow.so"
    source = Path(__file__).resolve().parents[2] / "flytrack_v3/narrow.c"
    subprocess.run(
        [
            compiler,
            "-O3",
            "-ffp-contract=off",
            "-std=c11",
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(out),
        ],
        check=True,
    )
    return out


@pytest.mark.parametrize("n", [1, 2, 3])
def test_cpu_narrow_preserves_products_and_gradient(library, n):
    mat = torch.tensor([[0.0, 1.0, -2.0], [0.0, 0.0, 0.0], [0.5, 0.0, 4.0]])
    csr = mat.to_sparse_csr()
    csr = torch.sparse_csr_tensor(
        csr.crow_indices().int(), csr.col_indices().int(), csr.values(), size=csr.shape
    )
    x = torch.arange(n * 3, dtype=torch.float32).view(n, 3).T.requires_grad_()
    with NarrowInference(library):
        with torch.no_grad():
            torch.testing.assert_close(torch.sparse.mm(csr, x), mat @ x, rtol=0, atol=0)
        torch.sparse.mm(csr, x).sum().backward()
    torch.testing.assert_close(x.grad, mat.sum(0)[:, None].expand_as(x))


def test_cpu_narrow_rejects_bad_columns(library):
    mat = torch.sparse_csr_tensor(
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
        torch.ones(1),
        size=(1, 2),
        check_invariants=False,
    )
    with torch.no_grad(), NarrowInference(library), pytest.raises(ValueError, match="CSR"):
        torch.sparse.mm(mat, torch.ones(2, 2))


def test_joint_temporal_features_reset_and_bound():
    from flytrack_v3.joint import TAUS, WIDTH, JointHead, history_features

    current = torch.arange(3 * WIDTH, dtype=torch.float32).view(3, WIDTH) / 10
    past = [torch.zeros_like(current) for _ in TAUS]
    x, h = history_features(current, past, torch.tensor([False, True, False]))
    assert x[1, WIDTH:].count_nonzero() == 0
    assert (h[0][2] > h[1][2]).all()
    head = JointHead()
    torch.testing.assert_close(head(x), current[:, :2], rtol=0, atol=0)
    with torch.no_grad():
        head.net[-1].bias.fill_(1e3)
    assert ((head(x) - current[:, :2]).abs() <= torch.tensor([2.50001, 0.65001])).all()


def test_joint_offline_labels_and_exact_resume(tmp_path):
    from flytrack_v3.distill import load_joint, supervised_targets, train_joint
    from flytrack_v3.joint import INPUTS

    torch.manual_seed(5)
    x = torch.randn(67, INPUTS)
    x[:2] = 0
    d = torch.linspace(0.4, 2, 67)
    d[1] = 1.9
    y = supervised_targets(
        x, d, torch.zeros_like(d), torch.zeros_like(d), torch.ones_like(d), "joint"
    )
    assert y[0, 0] < 0.2 and y[1, 0] > 0.75
    args = dict(backbone="a" * 64, hashes=["b" * 64], seed=42, batch=16, recipe="joint")
    a = train_joint((x, y), tmp_path / "full", epochs=4, **args)
    train_joint((x, y), tmp_path / "restart", epochs=1, **args)
    b = train_joint((x, y), tmp_path / "restart", epochs=4, resume=True, **args)
    assert a["steps"] == b["steps"] == 20
    assert a["weights"] == b["weights"] and a["losses"] == b["losses"]
    restored = load_joint(tmp_path / "restart", args["backbone"])
    assert torch.isfinite(restored(x)).all()
    with pytest.raises(ValueError, match="backbone"):
        load_joint(tmp_path / "restart", "c" * 64)
    with pytest.raises(ValueError, match="checkpoint"):
        train_joint((x, y), tmp_path / "restart", epochs=4, resume=True, **{**args, "seed": 43})


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_replay_keeps_buffers_after_capture_and_restores_reset():
    from types import SimpleNamespace

    class CounterActor:
        policy = SimpleNamespace(encoder=SimpleNamespace(channel_fractions=torch.ones(2)))

        def reset(self, batch, device):
            self.sensory = (torch.zeros(batch, device=device),)
            self.central = torch.zeros(batch, device=device)
            self.history = [torch.zeros(batch, device=device)]

        def act(self, obs, mask):
            self.sensory = (torch.where(mask, 0.0, self.sensory[0]) + obs["x"],)
            self.central = torch.where(mask, 0.0, self.central) + self.sensory[0]
            self.history = [torch.where(mask, 0.0, self.history[0]) + self.central]
            self.features = self.history[0]
            return self.central

    regular = CounterActor()
    replay = ReplayActor(CounterActor())
    for _ in range(2):
        regular.reset(32, "cuda")
        replay.reset(32, "cuda")
        for i in range(32):
            obs = {"x": torch.full((32,), float(i + 1), device="cuda")}
            mask = torch.arange(32, device="cuda") % 7 == i % 7
            torch.testing.assert_close(regular.act(obs, mask), replay.act(obs, mask))
            torch.testing.assert_close(regular.features, replay.features)
            torch.zeros(32, device="cuda").fill_(1000)
