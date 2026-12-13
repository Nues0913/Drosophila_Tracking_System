"""V3 actor constrained to the paper's MaleCNS core and ten descending neurons.

No learned module is attached to this actor. The original V2 weights identify
the graph and all frozen components. A V3 update can replace only the three
vectors listed in PLASTIC. Training supervision lives outside this module.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v2.contracts import validate_obs
from flytrack_v2.interfaces import policy_step
from flytrack_v2.model import (
    ConnectomeCoreV2,
    ConnectomePolicyV2,
    DNReadoutV2,
    SeedProjection,
    SensoryEncoderV2,
    load_policy,
)
from torch import nn

BACKBONES = "6e1ebb45fac6c9d961d9b49005d4d42bdf3be183b5c87a8b4cc8aae1d2df4b24"
GRAPH = "f14ae59534f60bf4dafeaafa1c41ef50a8fb8be7a211054864158b43bce391d1"
ORIGIN = "0ea1939ed362490ae8787e42c0f23dc7cae9e47cc2cbd20509bdf8d2da1ad332"
PLASTIC = ("core.gain_theta", "core.gain_delta", "core.tau_theta")
FROZEN_VERSION = "v3-frozen-2"
WORLD_VERSION = "v3-world-1"
STEER = {
    "DNa01": (10442, 10760),
    "DNa02": (523769, 10360),
    "DNa03": (519624, 10975),
    "DNb05": (10118, 10065),
    "DNp09": (10783, 11177),
}
SPEED = ("DNp09", "DNb05")
PRIMARY = ("VO2", "V2", "O2")
STRUCTURAL = ("RW2", "ER2")


def dn_matrices(graph, nodes):
    """Reconstruct the readout from biological IDs, independently of stored group arrays."""
    ids = graph.node_ids[nodes]
    if len(nodes) != 10 or len(set(ids)) != 10:
        raise ValueError("expected exactly ten distinct descending neurons")
    steer = np.zeros((10, len(STEER)), dtype=np.float32)
    speed = np.zeros((10, len(SPEED)), dtype=np.float32)
    for k, (cell, pair) in enumerate(STEER.items()):
        for body, side in zip(pair, (-1, 1), strict=True):
            found = np.flatnonzero(ids == body)
            if len(found) != 1:
                raise ValueError(f"missing DN {body}")
            i = found[0]
            j = nodes[i]
            if graph.type_names[graph.type_index[j]] != cell or graph.side[j] != side:
                raise ValueError("descending neuron type or side mismatch")
            steer[i, k] = -side
            if cell in SPEED:
                speed[i, SPEED.index(cell)] = 1
    return torch.from_numpy(steer), torch.from_numpy(speed)


def check_anatomy(p, structural_control=False):
    """Reject auxiliary controllers and require the original receptor and motor projection."""
    if (
        type(p) is not ConnectomePolicyV2
        or type(p.encoder) is not SensoryEncoderV2
        or type(p.projection) is not SeedProjection
        or type(p.core) is not ConnectomeCoreV2
        or type(p.readout) is not DNReadoutV2
        or set(p._modules) != {"encoder", "projection", "input_norm", "core", "readout"}
        or any(isinstance(m, (nn.RNNBase, nn.RNNCellBase, nn.Transformer)) for m in p.modules())
    ):
        raise ValueError("only the connectome actor is eligible")
    permitted = STRUCTURAL if structural_control else PRIMARY
    g, d = p.graph, p.readout
    if (
        p.variant not in permitted
        or g.origin_sha256 != ORIGIN
        or (not structural_control and g.source_sha256 != GRAPH)
        or (g.n_nodes, g.n_edges) != (8792, 185261)
        or p.core.substeps != 5
        or p.contract.control_dt != 0.05
        or p.contract.neural_dt != 0.01
        or (p.contract.v_max, p.contract.omega_max) != (0.5, 1.5)
        or (p.config.tau_min_s, p.config.tau_max_s) != (0.01, 10.0)
        or p.encoder.layout.code_size != 298
        or (p.config.initial_state, p.config.rest_settle_s) != ("rest", 8.0)
    ):
        raise ValueError("unregistered circuit, time constants or action range")
    mask = [p.variant != "O2"] * 2 + [p.variant != "V2"] * 2
    seeds = p.projection.seed_indices.cpu().numpy()
    nodes = d.node_indices.cpu().numpy()
    if (
        p.encoder.enabled.tolist() != mask
        or not np.array_equal(seeds, np.flatnonzero(g.input_mask))
        or np.any(g.input_mask[nodes])
    ):
        raise ValueError("unregistered input route")
    turn, velocity = dn_matrices(g, nodes)
    if (
        d.steer_types != tuple(STEER)
        or d.speed_types != SPEED
        or not d.rate_norm_fitted.item()
        or not torch.equal(turn, d.steer_means.cpu())
        or not torch.equal(velocity, d.speed_means.cpu())
        or not (d.rate_scale > 0).all().item()
    ):
        raise ValueError("readout differs from the paper's bilateral projection")


def fingerprint(tensors):
    digest = hashlib.sha256()
    for name, x in sorted(tensors.items()):
        a = x.detach().cpu().contiguous()
        digest.update(str((name, tuple(a.shape), a.dtype)).encode())
        digest.update(a.numpy().tobytes())
    return digest.hexdigest()


# Frozen settings used by the actor outside parameter and buffer registration.
# Deliberately omit device, source directory, backend choice and the derived rest cache.
_FROZEN_FIELDS = {
    "": ("variant", "contract", "config", "code_size", "central_state_size", "_non_readout_count"),
    "encoder": (
        "layout",
        "contract",
        "hill_n",
        "adaptation_ratio",
        "shared_adaptation",
        "adaptation_fraction",
        "channel_fractions",
    ),
    "encoder.frontend": (
        "source_sha256",
        "n_nodes",
        "n_ommatidia",
        "output_types",
        "features_per_eye",
        "substeps",
    ),
    "encoder.frontend.frozen": ("visual_bins", "control_dt", "neural_dt", "substeps"),
    "input_norm": ("layout", "std_floor", "fitted", "n_samples"),
    "projection": ("layout", "n_nodes", "enable_vision"),
    "core": ("config", "n_nodes", "neural_dt", "substeps"),
    "core.csr": ("order", "n_nodes"),
    "readout": ("steer_types", "speed_types", "steer_body_ids", "speed_body_ids"),
}


def _header(digest, *fields):
    data = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest.update(len(data).to_bytes(8, "little"))
    digest.update(data)


def _tensor_bytes(digest, tensor):
    """Preserve sparse index types, explicit zeros, ordering and duplicate COO entries."""
    x = tensor.detach()
    _header(digest, str(x.layout), str(x.dtype), tuple(x.shape))
    if x.layout == torch.strided:
        # Reading as bytes also handles scalar bool and bfloat16 without NumPy casts.
        data = x.resolve_conj().resolve_neg().cpu().reshape(-1)
        if data.stride(0) != 1:  # even contiguous singleton views can have a nonunit stride
            data = data.clone(memory_format=torch.contiguous_format)
        digest.update(data.view(torch.uint8).numpy())
    elif x.layout == torch.sparse_coo:
        _header(digest, x.is_coalesced())
        _tensor_bytes(digest, x._indices())
        _tensor_bytes(digest, x._values())
    elif x.layout in (torch.sparse_csr, torch.sparse_bsr):
        _tensor_bytes(digest, x.crow_indices())
        _tensor_bytes(digest, x.col_indices())
        _tensor_bytes(digest, x.values())
    elif x.layout in (torch.sparse_csc, torch.sparse_bsc):
        _tensor_bytes(digest, x.ccol_indices())
        _tensor_bytes(digest, x.row_indices())
        _tensor_bytes(digest, x.values())
    else:
        raise ValueError(f"unregistered tensor layout {x.layout}")


def _frozen_field(digest, name, value):
    if isinstance(value, torch.Tensor):
        _header(digest, "tensor", name)
        _tensor_bytes(digest, value)
    elif isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError(f"object array cannot identify frozen data: {name}")
        _header(digest, "array", name, value.dtype.str, value.shape)
        digest.update(value.tobytes(order="C"))
    else:
        if is_dataclass(value):
            value = asdict(value)
        elif isinstance(value, SimpleNamespace):
            value = vars(value)
        _header(digest, "setting", name, value)


def frozen_fingerprint(policy):
    """Hash all frozen circuit data, independent of host paths and tensor placement."""
    digest = hashlib.sha256(FROZEN_VERSION.encode("ascii") + b"\0")
    # Enumerate every path, including aliases. Module.to() may split shared buffers,
    # so neither Python object identity nor storage addresses belong in this digest.
    for name, value in sorted(policy.named_parameters(remove_duplicate=False)):
        if name not in PLASTIC:
            _header(digest, "parameter", name)
            _tensor_bytes(digest, value)
    for name, value in sorted(policy.named_buffers(remove_duplicate=False)):
        _header(digest, "buffer", name)
        _tensor_bytes(digest, value)
    for path, module in sorted(policy.named_modules(remove_duplicate=False)):
        for field in _FROZEN_FIELDS.get(path, ()):
            if hasattr(module, field):
                _frozen_field(digest, (path, field), getattr(module, field))
    graph = getattr(policy, "graph", None)
    if graph is not None:
        for field, value in sorted(vars(graph).items()):
            _frozen_field(digest, ("graph", field), value)
    return digest.hexdigest()


def changes(policy):
    """Export only the trainable vectors. Never include an alternative decoder."""
    params = dict(policy.named_parameters())
    return {name: params[name].detach().cpu().clone() for name in PLASTIC}


def install(policy, update):
    params = dict(policy.named_parameters())
    if set(update) != set(PLASTIC):
        raise ValueError("unexpected or missing circuit weights")
    for name, value in update.items():
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != params[name].shape
            or value.dtype != params[name].dtype
            or not torch.isfinite(value).all().item()
        ):
            raise ValueError(f"invalid circuit parameter {name}")
    with torch.no_grad():
        for name, value in update.items():
            params[name].copy_(value)
    policy._rest_cache = None


def observations(obs, contract):
    """Adapt three-sensor deployments by inserting an explicitly missing wind channel."""
    if set(obs) == {"vision", "odor", "valid"} and obs["valid"].shape[-1:] == (3,):
        flags = obs["valid"]
        obs = dict(obs, wind=flags.new_zeros((len(flags), 2)))
        obs["valid"] = torch.cat((flags, torch.zeros_like(flags[:, :1])), dim=1)
    validate_obs(obs, contract)
    return obs


class Circuit(nn.Module):
    """The state contains only the frozen flyvis/ORN state and central voltage."""

    def __init__(self, policy, *, structural_control=False):
        super().__init__()
        check_anatomy(policy, structural_control)
        self.policy = policy.eval().requires_grad_(False)
        self.structural_control = structural_control

    @property
    def contract(self):
        return self.policy.contract

    def initial_state(self, batch, device):
        p = self.policy
        return p.initial_sensory_state(batch, device), p.initial_central_state(batch, device)

    def forward(self, obs, state, reset_mask=None):
        sensory, voltage = state
        step, next_sensory, _ = policy_step(
            self.policy, observations(obs, self.contract), sensory, voltage, reset_mask
        )
        return step.dist.mode(), (next_sensory, step.central_state), step.aux["dn_rates"]


class CircuitActor:
    """Bound the interface used by 2D evaluation to observations and episode resets."""

    def __init__(self, circuit):
        self.circuit = circuit.eval()

    @torch.no_grad()
    def reset(self, batch, device):
        self.circuit.policy.refresh_rest_state(full=True)
        self.state = self.circuit.initial_state(batch, device)

    @torch.no_grad()
    def act(self, obs, reset_mask):
        command, self.state, self.features = self.circuit(obs, self.state, reset_mask)
        return command


def load_circuit(models, registry, variant, seed, device="cpu", *, structural_control=False):
    if file_sha256(registry) != BACKBONES:
        raise ValueError("unregistered backbone index")
    if variant not in (STRUCTURAL if structural_control else PRIMARY) or seed not in range(1, 6):
        raise ValueError("not a registered circuit and seed")
    folder = Path(models) / variant / f"seed_{seed}/stage2/final"
    entry = json.loads(Path(registry).read_text())[variant][str(seed)]
    if file_sha256(folder / "SHA256SUMS") != entry:
        raise ValueError("unexpected starting model")
    p = load_policy(folder, device=device)
    if p.config.init_seed != seed or p.variant != variant:
        raise ValueError("wrong model provenance")
    result = Circuit(p, structural_control=structural_control).eval()
    result.parent_digest = entry
    result.initial_dynamics = fingerprint(changes(p))
    result.initial_frozen = frozen_fingerprint(p)
    return result
