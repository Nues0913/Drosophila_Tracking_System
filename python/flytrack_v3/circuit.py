"""V3 actor constrained to the paper's MaleCNS core and ten descending neurons.

No learned module is attached to this actor. The original V2 weights identify
the graph and all frozen components. A V3 update can replace only the three
vectors listed in PLASTIC. Training supervision lives outside this module.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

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


def frozen_fingerprint(policy):
    return fingerprint({k: v for k, v in policy.state_dict().items() if k not in PLASTIC})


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
