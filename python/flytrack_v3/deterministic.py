"""Fixed-order CUDA inference for matched circuit perturbations.

A tile owns the entire sum for each output entry. No two programs update
the same location. The kernels never participate in weight optimization.
"""

from __future__ import annotations

import torch
from torch.overrides import TorchFunctionMode


def multiply(matrix, rates):
    if (
        torch.is_grad_enabled()
        or matrix.layout != torch.sparse_csr
        or rates.layout != torch.strided
        or matrix.ndim != 2
        or rates.ndim != 2
        or matrix.size(1) != rates.size(0)
        or 0 in matrix.shape
        or 0 in rates.shape
        or rates.numel() >= 2**31
        or matrix.size(0) * rates.size(1) >= 2**31
        or matrix.device != rates.device
        or not rates.is_cuda
        or matrix.dtype != torch.float32
        or rates.dtype != torch.float32
    ):
        raise ValueError("expected CUDA float32 CSR inference inputs")
    x = rates.contiguous()
    n, width = matrix.size(0), x.size(1)
    y = x.new_empty(n, width)
    b = min(64, 1 << (width - 1).bit_length())
    edges = 32 if b <= 8 else 16
    from ._csr_kernel import reduce_rows as launch

    with torch.cuda.device(rates.device):
        launch[(n, (width + b - 1) // b)](
            matrix.crow_indices().contiguous(),
            matrix.col_indices().contiguous(),
            matrix.values().contiguous(),
            x,
            y,
            width,
            edges,
            b,
            num_warps=1 if b <= 8 else 4,
        )
    return y


class MatchedInference(TorchFunctionMode):
    """Use the same summation layout in every group of an intervention."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def __enter__(self):
        if torch.is_grad_enabled():
            raise ValueError("inference only")
        return super().__enter__()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.sparse.mm and len(args) == 2 and not kwargs:
            self.calls += 1
            matrix, x = args
            if matrix.layout == torch.sparse_coo:
                matrix = matrix.coalesce().to_sparse_csr()
            return multiply(matrix, x)
        return func(*args, **(kwargs or {}))
