"""A fixed CSR row reduction for numerical audits.

Use one central column or two eyes for the actor audit, up to 16 central
columns for the replay audit. Never enabled during optimization.
"""

import torch
from torch.overrides import TorchFunctionMode


def row_sum(matrix, rates, max_columns=2):
    if matrix.layout == torch.sparse_coo:
        matrix = matrix.coalesce().to_sparse_csr()
    if (
        matrix.layout != torch.sparse_csr
        or matrix.ndim != 2
        or rates.ndim != 2
        or rates.layout != torch.strided
        or not 1 <= rates.shape[1] <= max_columns <= 16
        or matrix.shape[1] != rates.shape[0]
        or matrix.device != rates.device
        or rates.dtype != torch.float32
        or matrix.dtype != torch.float32
        or torch.is_grad_enabled()
    ):
        raise ValueError("expected a small float32 inference matrix")
    currents = rates.index_select(0, matrix.col_indices()) * matrix.values()[:, None]
    return torch.segment_reduce(currents, "sum", offsets=matrix.crow_indices(), axis=0)


class OrderedInference(TorchFunctionMode):
    def __init__(self, max_columns=2):
        super().__init__()
        self.calls = 0
        self.max_columns = max_columns

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if (
            func is torch.sparse.mm
            and len(args) == 2
            and not kwargs
            and not torch.is_grad_enabled()
        ):
            self.calls += 1
            return row_sum(*args, max_columns=self.max_columns)
        return func(*args, **(kwargs or {}))
