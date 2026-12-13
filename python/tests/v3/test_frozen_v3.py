"""Frozen circuit identity and cross-width CSR inference regressions."""

import re

import pytest
import torch
from flytrack_v2.model import build_policy
from flytrack_v2.train.config import CONFIG_DIR, read_yaml
from flytrack_v3.circuit import FROZEN_VERSION, PLASTIC, changes, fingerprint, frozen_fingerprint
from flytrack_v3.cpu import ScipyInference
from flytrack_v3.deterministic import (
    BLOCK_B,
    BLOCK_E,
    NUM_WARPS,
    MatchedInference,
    _padded_rates,
    disable_tf32,
)
from torch import nn

WIDTHS = (1, 8, 16, 64, 69)


@pytest.fixture(scope="module")
def policy():
    # Use the registered graph and frontend. No saved model or training data needed.
    recipe = read_yaml(CONFIG_DIR / "a3_v15.yaml")["stage1"]
    config = {k.removeprefix("model."): v for k, v in recipe.items() if k.startswith("model.")}
    return build_policy("VO2", config).eval().requires_grad_(False)


def test_dense_hash_is_unchanged_and_frozen_domain_is_separate():
    data = {"b": torch.arange(6.0).reshape(2, 3).T, "a": torch.tensor(-8, dtype=torch.int32)}
    assert fingerprint(data) == "92bc53abd1fddd3ec6c35a883c6755066b4c169394a183c5dce31c322dab7cb8"
    assert FROZEN_VERSION == "v3-frozen-2"
    m = nn.Linear(1, 1)
    assert re.fullmatch("[0-9a-f]{64}", frozen_fingerprint(m))
    assert frozen_fingerprint(m) != fingerprint(m.state_dict())


def test_only_plastic_vectors_are_excluded(policy):
    frozen = frozen_fingerprint(policy)
    original = fingerprint(changes(policy))
    for name in PLASTIC:
        value = policy.get_parameter(name)
        saved = value.clone()
        try:
            value.add_(1)
            assert frozen_fingerprint(policy) == frozen
            assert fingerprint(changes(policy)) != original
        finally:
            value.copy_(saved)
    assert fingerprint(changes(policy)) == original


def test_registered_and_unregistered_inference_data_are_bound(policy):
    before = frozen_fingerprint(policy)
    state = policy.state_dict()
    for name, x in (
        ("DN membership", policy.readout.node_indices),
        ("steer", policy.readout.steer_means),
        ("speed", policy.readout.speed_means),
        ("rate normalization", policy.readout.rate_scale),
        ("speed weights", policy.readout.speed_weight),
        ("ORN", policy.encoder.odor_baseline),
        ("sensor mask", policy.encoder.enabled),
        ("adaptation", policy.encoder.channel_fractions),
        ("retina", policy.encoder.frontend.frozen.input_node),
        ("visual weights", policy.encoder.frontend.frozen.weight.values()),
        ("pooling", policy.encoder.frontend.frozen.pooling.values()),
        ("source", policy.projection.source_index),
        ("normalization", policy.input_norm.mean),
        ("normalization std", policy.input_norm.std),
        ("signed fraction", policy.core.signed_fraction),
        ("edge label", policy.core.edge_label),
        ("CSR column", policy.core.csr.columns),
        ("transpose", policy.core.csr.transpose_order),
        ("plastic bound", policy.core.plastic_hi),
        ("bias", policy.core.bias),
        ("graph", policy.graph.pre),
        ("ordering", policy.core.csr.order),
    ):
        index = (0,) * x.ndim
        saved = x[index].item()
        try:
            x[index] = not saved if isinstance(saved, bool) else saved + 1
            assert frozen_fingerprint(policy) != before, name
        finally:
            x[index] = saved
    assert "readout.node_indices" not in state and "core.signed_fraction" not in state
    assert "encoder.channel_fractions" not in dict(policy.named_buffers())
    assert frozen_fingerprint(policy) == before


def test_effective_receptor_settings_are_distinct_from_model_config(policy):
    original = frozen_fingerprint(policy)
    ratio = policy.encoder.adaptation_ratio
    try:
        policy.encoder.adaptation_ratio = ratio / 2
        assert frozen_fingerprint(policy) != original
    finally:
        policy.encoder.adaptation_ratio = ratio
    assert frozen_fingerprint(policy) == original


def test_aliases_and_tensor_views_identify_the_same_content():
    m = nn.Module()
    x = torch.tensor([1, 2, 3])[::2][:1]
    m.register_buffer("first", x, persistent=False)
    m.register_buffer("second", x, persistent=False)
    original = frozen_fingerprint(m)
    m.second = torch.tensor([1])
    assert frozen_fingerprint(m) == original
    m.second[0] = 2
    assert frozen_fingerprint(m) != original
    del m.second
    assert frozen_fingerprint(m) != original


def test_sparse_identity_preserves_representation_even_if_dense_values_agree():
    def csr(ptr=(0, 1, 1), col=1, value=0.0, dtype=torch.int32, shape=(2, 3)):
        return torch.sparse_csr_tensor(
            torch.tensor(ptr, dtype=dtype),
            torch.tensor([col], dtype=dtype),
            torch.tensor([value]),
            size=shape,
        )

    base = csr()
    coo = base.to_sparse_coo()
    duplicate = torch.sparse_coo_tensor([[0, 0], [1, 1]], [1.0, -1.0], (2, 3))
    cases = [
        base,
        csr(ptr=(0, 0, 1)),
        csr(col=0),
        csr(dtype=torch.int64),
        coo,
        duplicate,
        duplicate.coalesce(),
        base.to_dense(),
        csr(value=1.0),
        csr(shape=(2, 4)),
        base.double(),
    ]
    hashes = []
    m = nn.Module()
    for tensor in cases:
        m.register_buffer("weights", tensor, persistent=False)
        hashes.append(frozen_fingerprint(m))
    # Coalescing the duplicate makes the explicitly stored zero in coo.
    assert hashes[4] == hashes[6]
    assert len(set(hashes)) == len(cases) - 1


@pytest.mark.gpu
def test_frozen_identity_survives_cpu_cuda_roundtrip(policy):
    original = frozen_fingerprint(policy)
    try:
        policy.to("cuda")
        assert frozen_fingerprint(policy) == original
    finally:
        policy.to("cpu")
    assert frozen_fingerprint(policy) == original


def test_disable_tf32_covers_both_backends():
    backends = (torch.backends.cuda.matmul, torch.backends.cudnn)
    original = [backend.allow_tf32 for backend in backends]
    try:
        for backend in backends:
            backend.allow_tf32 = True
        disable_tf32()
        assert not any(backend.allow_tf32 for backend in backends)
    finally:
        for backend, saved in zip(backends, original, strict=True):
            backend.allow_tf32 = saved


def test_csr_tiles_have_fixed_alignment_and_ignore_padding():
    assert (BLOCK_E, BLOCK_B, NUM_WARPS) == (16, 16, 4)
    for width in WIDTHS:
        x = torch.arange(width * 17, dtype=torch.float32).view(width, 17).T
        padded = _padded_rates(x, rows=3)
        assert padded.is_contiguous() and padded.shape[1] % BLOCK_B == 0
        assert padded.shape[1] - width < BLOCK_B
        assert torch.equal(padded[:, :width], x)
        assert not padded[:, width:].count_nonzero()
    with pytest.raises(ValueError, match="int32"):
        _padded_rates(torch.ones(2, 1), 2**27)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@torch.no_grad()
def test_same_csr_columns_across_rest_and_batched_widths(device, index_dtype):
    # Include an empty row, the original 17-edge counterexample and a long fan-in.
    rng = torch.Generator().manual_seed(29)
    dense = torch.randn(4, 257, generator=rng)
    dense[0].zero_()
    dense[1, 17:] = 0
    dense[2, 67:] = 0
    csr = dense.to_sparse_csr()
    matrix = torch.sparse_csr_tensor(
        csr.crow_indices().to(index_dtype),
        csr.col_indices().to(index_dtype),
        csr.values(),
        size=dense.shape,
    ).to(device)
    x = torch.randn(max(WIDTHS), dense.size(1), generator=rng).T.to(device)
    reference = (dense.double() @ x.cpu().double()).float()
    with MatchedInference() if device == "cuda" else ScipyInference():
        batch = torch.sparse.mm(matrix, x)
        torch.testing.assert_close(batch.cpu(), reference, rtol=1e-5, atol=1e-5)
        for width in WIDTHS:
            result = torch.sparse.mm(matrix, x[:, :width])
            # Numeric equality cannot distinguish positive and negative zero.
            assert result.dtype == batch.dtype == torch.float32
            assert torch.equal(result.view(torch.int32), batch[:, :width].view(torch.int32))
            assert not result[0].count_nonzero()
