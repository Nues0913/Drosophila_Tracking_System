"""Single-agent deployment of frozen dense states and CSR operators on CPU.

Use only with evaluation bundles. The visual kernel performs the same five
ReLU and voltage updates. The central kernel leaves the rate nonlinearity in
PyTorch. Weight preparation is done once outside the control loop.
"""

import ctypes
from pathlib import Path

import torch
from torch import nn


def floats(value, shape):
    if (
        value.device.type != "cpu"
        or value.layout != torch.strided
        or value.is_neg()
        or value.dtype != torch.float32
        or value.shape != shape
    ):
        raise ValueError("expected single-agent float32 CPU tensor")
    return value.contiguous()


class CompactMatrix:
    def __init__(self, csr, library):
        if (
            csr.ndim != 2
            or csr.layout != torch.sparse_csr
            or csr.device.type != "cpu"
            or not 0 < csr.size(1) <= 65536
            or not 0 < csr.size(0) < 2**31
            or csr._nnz() >= 2**31
        ):
            raise ValueError("expected a small CPU sparse matrix")
        rows, cols = self.rows, self.cols = csr.size()
        ptr, col = csr.crow_indices(), csr.col_indices()
        if (
            ptr.shape != (rows + 1,)
            or ptr[0] != 0
            or ptr[-1] != csr._nnz()
            or (ptr[1:] < ptr[:-1]).any()
            or col.shape != (csr._nnz(),)
            or (col < 0).any()
            or (col >= cols).any()
        ):
            raise ValueError("invalid CSR indices")
        values = floats(csr.values(), (csr._nnz(),))
        if not values.isfinite().all():
            raise ValueError("invalid CSR values")
        self.owners = (
            ptr.to(torch.int32).contiguous().clone(),
            col.to(torch.uint16).contiguous(),
            values.detach().clone(),
        )
        self.addresses = tuple(a.data_ptr() for a in self.owners)
        self.multiply = library.flytrack_compact
        self.multiply.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 5
        self.multiply.restype = None

    def __call__(self, x):
        if x.ndim != 2 or x.shape[1] not in (1, 2):
            raise ValueError("unsupported number of columns")
        x = floats(x, (self.cols, x.shape[1]))
        out = x.new_empty(self.rows, x.size(1))
        self.multiply(self.rows, x.size(1), *self.addresses, x.data_ptr(), out.data_ptr())
        return out


class Binocular(nn.Module):
    def __init__(self, source, library):
        super().__init__()
        self.source = source
        frozen = source.frozen
        self.n = source.n_nodes
        self.cycles = source.substeps
        self.weight = CompactMatrix(frozen.weight, library)
        self.pool = frozen.pooling
        if (
            self.weight.rows != self.n
            or self.weight.cols != self.n
            or self.pool.size(1) != self.n
            or self.pool.size(0) != source.features_per_eye
            or not 0 < self.cycles < 1000
        ):
            raise ValueError("incorrect frozen frontend")
        self.bias = floats(frozen.bias, (self.n,)).clone()
        self.ratio = floats(source.ratio, (self.n, 1)).clone()
        self.kernel = library.flytrack_binocular
        self.kernel.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 10
        self.kernel.restype = None

    def initial_state(self, batch_size, device):
        return self.source.initial_state(batch_size, device)

    def reset(self, state, mask):
        return self.source.reset(state, mask)

    def forward(self, vision, state, valid):
        if (
            torch.is_grad_enabled()
            or self.training
            or valid.shape != (1, 2)
            or valid.device.type != "cpu"
        ):
            raise ValueError("binocular kernel requires one frozen CPU policy")
        flags = (valid > 0).to(torch.uint8).contiguous()
        voltage = floats(state, (self.n, 2)).clone()
        image = floats(vision, (1, 2, self.source.n_ommatidia))[0]
        current = torch.zeros_like(voltage)
        frozen = self.source.frozen
        current.index_add_(0, frozen.input_node, image[:, frozen.input_ommatidium].T)
        rates = torch.empty_like(voltage)
        scratch = torch.empty_like(voltage)
        self.kernel(
            self.n,
            self.cycles,
            *self.weight.addresses,
            self.bias.data_ptr(),
            self.ratio.data_ptr(),
            current.data_ptr(),
            flags.data_ptr(),
            voltage.data_ptr(),
            rates.data_ptr(),
            scratch.data_ptr(),
        )
        result = torch.sparse.mm(self.pool, rates).T
        return torch.where(flags.bool().T, result, 0.0).unsqueeze(0), voltage


class StaticCore(nn.Module):
    def __init__(self, core, library):
        super().__init__()
        self.source = core
        self.matrix = CompactMatrix(core.csr.matrix(core.weight_values()), library)
        exponent = -core.neural_dt / core.time_constants()[core.node_type, None]
        self.decay = exponent.exp()
        self.update = -exponent.expm1()
        self.bias = core.bias[core.node_type, None]
        self.versions = [p._version for p in core.parameters()]

    def rates(self, voltage):
        return self.source.rates(voltage)

    def initial_state(self, batch_size, device):
        return self.source.initial_state(batch_size, device)

    def forward(self, voltage, external):
        if (
            torch.is_grad_enabled()
            or self.training
            or voltage.shape != (1, self.matrix.cols)
            or self.versions != [p._version for p in self.source.parameters()]
        ):
            raise ValueError("static core requires an unchanged single-agent policy")
        drive = external.T + self.bias
        v = voltage.T
        for _ in range(self.source.substeps):
            v = self.decay * v + self.update * (drive + self.matrix(self.rates(v)))
        return v.T


@torch.no_grad()
def prepare_runtime(adapter, path):
    if adapter.training or next(adapter.parameters()).device.type != "cpu":
        raise ValueError("requires CPU evaluation")
    library = ctypes.CDLL(str(Path(path).resolve(strict=True)))
    policy = adapter.policy
    if isinstance(policy.encoder.frontend, Binocular):
        raise ValueError("already prepared")
    vision = Binocular(policy.encoder.frontend, library).eval()
    if hasattr(policy, "core"):
        policy.core = StaticCore(policy.core, library).eval()
    policy.encoder.frontend = vision
    return adapter
