"""Inference-only CSR for CPU PyTorch builds without a fast matrix-vector product."""

import ctypes
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode


class NarrowInference(TorchFunctionMode):
    """Use a locally compiled narrow.c for float32 CPU CSR times one or two columns."""

    def __init__(self, path):
        super().__init__()
        self.apply = ctypes.CDLL(str(Path(path).resolve(strict=True))).flytrack_narrow
        self.apply.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 5
        self.apply.restype = ctypes.c_int

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if (
            func is torch.sparse.mm
            and len(args) == 2
            and not kwargs
            and not torch.is_grad_enabled()
        ):
            a, x = args
            if (
                a.layout == torch.sparse_csr
                and a.dtype == x.dtype == torch.float32
                and a.device.type == x.device.type == "cpu"
                and x.layout == torch.strided
                and a.ndim == x.ndim == 2
                and x.shape[1] in (1, 2)
                and x.shape[0] == a.shape[1]
                and max(*a.shape, a._nnz()) < 2**31
                and not (a.is_neg() or x.is_neg())
            ):
                offset, index, weights = a.crow_indices(), a.col_indices(), a.values()
                if (
                    offset.dtype == index.dtype == torch.int32
                    and offset.shape == (a.size(0) + 1,)
                    and weights.shape == index.shape == (a._nnz(),)
                ):
                    y = x.new_empty((a.size(0), x.size(1)))
                    arrays = [v.contiguous() for v in (offset, index, weights, x, y)]
                    code = self.apply(
                        *a.shape, a._nnz(), x.size(1), *(v.data_ptr() for v in arrays)
                    )
                    if code:
                        raise ValueError("invalid CSR structure")
                    return y
        return func(*args, **(kwargs or {}))
