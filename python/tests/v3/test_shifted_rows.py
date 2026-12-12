"""The shifted-row SIMD kernel must preserve the complete float32 trajectory."""

import ctypes
import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest


def compile_one(tmp, optimized):
    key = "FLYTRACK_TEST_SHIFTED" if optimized else "FLYTRACK_TEST_FUSED_BINOCULAR"
    if key in os.environ:
        return Path(os.environ[key])
    compiler = shutil.which("cc")
    if not compiler:
        pytest.skip("needs a C compiler or prebuilt test libraries")
    machine = platform.machine()
    flags = []
    if machine == "x86_64":
        info = Path("/proc/cpuinfo")
        if not info.exists() or not {"avx2", "fma"} <= set(info.read_text().split()):
            pytest.skip("x86 vectors require AVX2 and FMA")
        flags.extend(["-mavx2", "-mfma"])
    elif machine not in ("aarch64", "arm64"):
        pytest.skip("shifted pairs require arm64 or x86_64")
    if optimized:
        flags.append("-DFLYTRACK_SHIFT_ROWS")
    target = tmp / (key + ".so")
    subprocess.run(
        [
            compiler,
            "-std=c11",
            "-Wall",
            "-O3",
            "-ffp-contract=off",
            "-DFLYTRACK_CSR_FMA",
            "-fPIC",
            "-shared",
            *flags,
            str(Path(__file__).resolve().parents[2] / "flytrack_v3/binocular.c"),
            "-lm",
            "-o",
            str(target),
        ],
        check=True,
    )
    return target


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("shift")
    outputs = []
    for selected in (False, True):
        fn = ctypes.CDLL(str(compile_one(tmp, selected))).flytrack_binocular
        fn.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 10
        fn.restype = None
        outputs.append(fn)
    return outputs


@pytest.mark.parametrize("cycles", [1, 2, 5])
@pytest.mark.parametrize("mask", [[0, 0], [0, 1], [1, 0], [1, 1]])
def test_matching_substeps_after_csr_changes(kernels, cycles, mask):
    rng = np.random.default_rng(439)
    n = 69
    # Mixed groups, empty rows and a final non-aligned tail. Some runs extend
    # all the way to the last legal source index.
    groups = [8, 10, 4, 16, 5, 8, 0, 7, 10]
    indices, weights, ptr = [], [], [0]
    for count in groups:
        if not count:
            ptr.append(len(indices))
            continue
        starts = [0, 4, 6, 10, 15, n - count]
        values = rng.normal(size=len(starts))
        for j in range(count):
            indices.extend(i + j for i in starts)
            weights.extend(values)
            ptr.append(len(indices))
    assert len(ptr) == n + 1
    indices = np.asarray(indices, dtype=np.uint16)
    ptr = np.asarray(ptr, dtype=np.int32)
    weights = np.asarray(weights, dtype=np.float32)
    flags = np.asarray(mask, dtype=np.uint8)
    bias = rng.normal(size=n).astype(np.float32)
    ratio = rng.random(n, dtype=np.float32)
    current = rng.normal(size=(n, 2)).astype(np.float32)
    volts = rng.normal(size=(n, 2)).astype(np.float32)
    initial = (ptr, indices, weights, bias, ratio, current, flags)

    def call(fn):
        state = volts.copy()
        rates = np.empty_like(state)
        scratch = np.empty_like(state)
        fn(n, cycles, *(a.ctypes.data for a in (*initial, state, rates, scratch)))
        return np.stack([state, rates]).view(np.uint32)

    for change in ("original", "reweight", "reindex", "shorten"):
        if change == "reweight":
            weights[ptr[3] + 4] = 5.0
        if change == "reindex":
            indices[ptr[23] + 3] -= 1
        if change == "shorten":
            ptr[48] -= 1
        np.testing.assert_array_equal(call(kernels[0]), call(kernels[1]))
