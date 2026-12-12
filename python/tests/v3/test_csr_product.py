"""The native sparse BLAS on ARM can fuse its AXPY. Keep both kernels aligned."""

import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from flytrack_v3.compact import Binocular, CompactMatrix
from flytrack_v3.narrow import NarrowInference


@pytest.fixture(scope="module")
def fused_libraries(tmp_path_factory):
    directory = tmp_path_factory.mktemp("fused")
    outputs = []
    for name in ("binocular", "narrow"):
        provided = os.environ.get(f"FLYTRACK_TEST_FUSED_{name.upper()}")
        if provided:
            outputs.append(Path(provided))
            continue
        cc = shutil.which("cc")
        if not cc:
            pytest.skip("provide both fused kernels or a C compiler")
        source = Path(__file__).resolve().parents[2] / "flytrack_v3" / (name + ".c")
        lib = directory / (name + ".so")
        subprocess.run(
            [
                cc,
                "-std=c11",
                "-O3",
                "-shared",
                "-fPIC",
                "-ffp-contract=off",
                "-DFLYTRACK_CSR_FMA",
                str(source),
                "-lm",
                "-o",
                str(lib),
            ],
            check=True,
        )
        outputs.append(lib)
    return ctypes.CDLL(str(outputs[0])), outputs[1]


def example():
    # (1 + u)(1 - u) rounds to 1 in float32. Subtracting 1 in the
    # same operation retains the exact residual -u^2.
    u = 2**-13
    csr = torch.sparse_csr_tensor(
        torch.tensor([0, 0, 0, 2], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([-1.0, 1 + u]),
        size=(3, 3),
    )
    return csr, torch.tensor([[1.0], [1 - u], [0.0]]), -u * u


@pytest.mark.parametrize("width", [1, 2])
def test_fused_kernel_preserves_small_cancellation(fused_libraries, width):
    compiled, narrow = fused_libraries
    csr, data, residual = example()
    x = data.expand(-1, width).contiguous()
    expected = torch.zeros_like(x)
    expected[2] = residual
    with torch.no_grad(), NarrowInference(narrow):
        torch.testing.assert_close(torch.sparse.mm(csr, x), expected, atol=0, rtol=0)
    y = CompactMatrix(csr, compiled)(x)
    torch.testing.assert_close(y, expected, atol=0, rtol=0)


def test_only_sparse_accumulation_uses_fusion(fused_libraries):
    compact, _ = fused_libraries
    csr, data, residual = example()
    src = SimpleNamespace(
        n_nodes=3,
        substeps=1,
        ratio=torch.ones(3, 1),
        n_ommatidia=3,
        features_per_eye=3,
        frozen=SimpleNamespace(
            weight=csr,
            pooling=torch.eye(3).to_sparse_coo(),
            input_node=torch.arange(3),
            input_ommatidium=torch.arange(3),
            bias=torch.zeros(3),
        ),
    )
    op = Binocular(src, compact).eval()
    with torch.no_grad():
        _, state = op(torch.zeros(1, 2, 3), data.expand(-1, 2).clone(), torch.ones(1, 2))
    assert state[2].tolist() == [residual, residual]
    # This recurrence, outside the sparse accumulation, must still round at
    # the multiplication. A blanket compiler switch would return -u^2.
    u = 2**-13
    op.ratio[0] = 1 - u
    op.bias[0] = u
    state[0] = -1.0
    with torch.no_grad():
        _, result = op(torch.zeros(1, 2, 3), state, torch.ones(1, 2))
    assert result[0].tolist() == [0.0, 0.0]
