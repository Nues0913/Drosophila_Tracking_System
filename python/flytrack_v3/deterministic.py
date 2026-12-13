"""Fixed-order CUDA inference for matched circuit perturbations.

A tile owns the entire sum for each output entry. No two programs update
the same location. The kernels never participate in weight optimization.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

# Keep the full reduction tile and launch geometry identical, including single-column
# rest evolution. A different column width can otherwise change how tl.sum splits lanes.
BLOCK_E = 16
BLOCK_B = 16
NUM_WARPS = 4


def disable_tf32():
    """Require IEEE float32 products in the actor's dense paths."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _padded_rates(rates, rows):
    # Use the same aligned stride class for every width, including width=1.
    padding = -rates.size(1) % BLOCK_B
    if max(rows, rates.size(0)) * (rates.size(1) + padding) >= 2**31:
        raise ValueError("padded CSR matrix product exceeds int32 addressing")
    return F.pad(rates, (0, padding)).contiguous() if padding else rates.contiguous()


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
        or matrix.device != rates.device
        or not rates.is_cuda
        or matrix.dtype != torch.float32
        or rates.dtype != torch.float32
    ):
        raise ValueError("expected CUDA float32 CSR inference inputs")
    x = _padded_rates(rates, matrix.size(0))
    n, width = matrix.size(0), x.size(1)
    y = x.new_empty(n, width)
    from ._csr_kernel import reduce_rows as launch

    with torch.cuda.device(rates.device):
        launch[(n, width // BLOCK_B)](
            matrix.crow_indices().contiguous(),
            matrix.col_indices().contiguous(),
            matrix.values().contiguous(),
            x,
            y,
            width,
            BLOCK_E,
            BLOCK_B,
            num_warps=NUM_WARPS,
        )
    return y[:, : rates.size(1)].contiguous()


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
