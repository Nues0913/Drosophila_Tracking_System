"""Inference-only CPU translation of the fixed sm80 CSR summation order."""

import ctypes
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode


class ReplayOrder(TorchFunctionMode):
    def __init__(self, path):
        super().__init__()
        self.multiply = ctypes.CDLL(str(Path(path).resolve(strict=True))).flytrack_motion_mm
        self.multiply.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 5
        self.multiply.restype = ctypes.c_int
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not torch.sparse.mm:
            return func(*args, **(kwargs or {}))
        if torch.is_grad_enabled() or kwargs or len(args) != 2:
            raise ValueError("offline inference only")
        a, x = args
        if a.layout == torch.sparse_coo:
            a = a.coalesce().to_sparse_csr()
        if (
            a.layout != torch.sparse_csr
            or x.layout != torch.strided
            or a.ndim != 2
            or x.ndim != 2
            or a.shape[1] != x.shape[0]
            or a.dtype != torch.float32
            or x.dtype != a.dtype
            or a.device.type != "cpu"
            or a.device != x.device
            or x.is_neg()
            or max(*a.shape, x.shape[1], a._nnz()) >= 2**30
        ):
            raise ValueError("unregistered matrix shape, device or dtype")
        ptr, col, v = a.crow_indices(), a.col_indices(), a.values()
        if (
            ptr.shape != (a.shape[0] + 1,)
            or col.shape != v.shape
            or v.shape != (a._nnz(),)
            or v.is_neg()
        ):
            raise ValueError("invalid CSR rows")
        out = x.new_empty(a.shape[0], x.shape[1])
        tensors = [t.contiguous() for t in (ptr.int(), col.int(), v, x, out)]
        if self.multiply(*a.shape, a._nnz(), x.shape[1], *(t.data_ptr() for t in tensors)):
            raise ValueError("invalid CSR indices")
        self.calls += 1
        return out
