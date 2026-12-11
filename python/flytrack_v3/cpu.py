"""Optional CSR inference backend for ARM builds of PyTorch without MKL."""

import torch
from torch.overrides import TorchFunctionMode


class ScipyInference(TorchFunctionMode):
    """Only intercept the two-operand float32 CSR product in a no-grad context."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if (
            func is torch.sparse.mm
            and len(args) == 2
            and not kwargs
            and not torch.is_grad_enabled()
        ):
            a, b = args
            if (
                a.layout == torch.sparse_csr
                and a.dtype == b.dtype == torch.float32
                and a.device.type == b.device.type == "cpu"
                and b.layout == torch.strided
            ):
                from scipy.sparse import csr_matrix

                matrix = csr_matrix(
                    (a.values().numpy(), a.col_indices().numpy(), a.crow_indices().numpy()),
                    shape=a.shape,
                )
                return torch.from_numpy(matrix @ b.numpy())
        return func(*args, **(kwargs or {}))
