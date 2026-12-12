import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from flytrack_v3.compact import Binocular, CompactMatrix

SOURCE = Path(__file__).resolve().parents[2] / "flytrack_v3/binocular.c"


@pytest.fixture(scope="module")
def compact_library(tmp_path_factory):
    path = os.environ.get("FLYTRACK_TEST_COMPACT")
    if path is None:
        compiler = shutil.which("cc")
        if not compiler:
            pytest.skip("requires C compiler or FLYTRACK_TEST_COMPACT")
        path = tmp_path_factory.mktemp("compact") / "lib.so"
        subprocess.run(
            [
                compiler,
                "-std=c11",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(SOURCE),
                "-o",
                str(path),
            ],
            check=True,
        )
    return ctypes.CDLL(str(path))


def test_checked_matrix_rejects_bad_inputs(compact_library):
    m = torch.eye(5).to_sparse_csr()
    packed = CompactMatrix(m, compact_library)
    for count in (1, 2):
        x = torch.randn(5, count)
        torch.testing.assert_close(packed(x), x)
    with pytest.raises(ValueError):
        packed(torch.zeros(5, 3))
    with pytest.raises(ValueError):
        packed(torch.zeros(4, 2))
    with pytest.raises(ValueError):
        packed(torch.zeros(5, 1, dtype=torch.float64))
    with pytest.raises(ValueError):
        CompactMatrix(m.to_dense(), compact_library)
    m.col_indices()[0] = 5
    with pytest.raises(ValueError):
        CompactMatrix(m, compact_library)


@pytest.mark.parametrize("cycles", [2, 5])
@pytest.mark.parametrize("pair", [(0, 1), (1, 1), (1, 0), (0, 0)])
def test_both_eyes_match_substep_reference(compact_library, cycles, pair):
    torch.manual_seed(13)
    n = 24
    a = torch.randn(n, n) / 8
    a[a.abs() < 0.08] = 0
    bias = torch.randn(n)
    ratio = torch.rand(n, 1)
    valid = torch.tensor([pair], dtype=torch.bool)
    original = torch.randn(n, 2)
    v = original.clone()
    image = torch.rand(1, 2, n)
    source = SimpleNamespace(
        n_nodes=n,
        substeps=cycles,
        ratio=ratio,
        n_ommatidia=n,
        features_per_eye=n,
        frozen=SimpleNamespace(
            weight=a.to_sparse_csr(),
            pooling=torch.eye(n).to_sparse_coo(),
            input_node=torch.arange(n),
            input_ommatidium=torch.arange(n),
            bias=bias,
        ),
    )
    operator = Binocular(source, compact_library).eval()
    with torch.no_grad():
        y, out = operator(image, original, valid)
    torch.testing.assert_close(v, original)
    for _ in range(cycles):
        recurrent = torch.zeros_like(v)
        for k in range(n):
            recurrent += a[:, k : k + 1] * torch.relu(v[k : k + 1])
        v = torch.where(valid, (bias[:, None] - v + recurrent + image[0].T) * ratio + v, v)
    torch.testing.assert_close(v, out, atol=0, rtol=0)
    torch.testing.assert_close((v.relu() * valid).T[None], y, atol=0, rtol=0)
