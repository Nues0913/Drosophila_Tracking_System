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
