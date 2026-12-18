"""Circuit-only inference and verification. No teacher, optimizer or policy heads."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from flytrack_core.contracts import file_sha256
from torch import nn

from .circuit import (
    FROZEN_VERSION,
    PLASTIC,
    PRIMARY,
    SPEED,
    STEER,
    WORLD_VERSION,
    changes,
    fingerprint,
    frozen_fingerprint,
    install,
    load_circuit,
)
from .stability import quiet

ARCHITECTURE = "MaleCNS-ten-DN"
SCHEMA = 2
BASE = (
    "SHA256SUMS",
    "frontend.npz",
    "graph.npz",
    "input_norm.npz",
    "model_card.json",
    "sensor_contract.json",
    "weights.pt",
)
# SHA256SUMS for the frozen seed-1 engineering comparison only.
RELEASES = frozenset(
    {
        "9d83e0fa77de48b9fc82bc7de52392f01c95fc8ba75bc4af1b4c5fe857f4fe26",  # VO3
        "a6fd67a7ccffcdea8dc820ffced3a0c28625c4e14cac89a30559a305b5c4acc5",  # V3
    }
)


class Runtime(nn.Module):
    """ROS-compatible call convention with the exact scientific actor and its state."""

    def __init__(self, circuit):
        super().__init__()
        self.circuit = circuit
        nodes = torch.as_tensor(self.policy.graph.node_ids, dtype=torch.int64)
        self.register_buffer("node_ids", nodes, persistent=False)

    @property
    def policy(self):
        return self.circuit.policy

    def initial_state(self, batch_size, device):
        return self.circuit.initial_state(batch_size, device)

    def forward(self, obs, state):
        command, new_state, _ = self.circuit(obs, state)
        # The telemetry is emitted only after the command has been computed.
        return command, new_state, self.policy.core.rates(new_state[1])


def base_path(parent, seed):
    if parent not in PRIMARY or type(seed) is not int or seed not in range(1, 6):
        raise ValueError("invalid parent for a V3 circuit")
    return Path("original") / parent / f"seed_{seed}" / "stage2" / "final"


def expected(parent, seed):
    prefix = base_path(parent, seed)
    return {str(prefix / name) for name in BASE} | {
        "model_card.json",
        "sensor_contract.json",
        "backbones.json",
        "vectors.pt",
    }


def card_fields(card):
    if (
        not isinstance(card, dict)
        or card.get("spec_version") != "v3"
        or card.get("frozen_version") != FROZEN_VERSION
        or card.get("world_version") != WORLD_VERSION
        or card.get("schema_version") != SCHEMA
        or card.get("architecture") != ARCHITECTURE
        or card.get("parameters") != list(PLASTIC)
        or card.get("turn") != {k: list(ids) for k, ids in STEER.items()}
        or card.get("speed") != list(SPEED)
        or not isinstance(card.get("provenance"), dict)
        or set(card)
        != {
            "spec_version",
            "world_version",
            "frozen_version",
            "schema_version",
            "architecture",
            "parameters",
            "turn",
            "speed",
            "variant",
            "frozen",
            "dynamics",
            "provenance",
            "vectors",
        }
    ):
        raise ValueError("not a circuit-only model card")
    meta = card["provenance"]
    parent, seed = meta.get("parent_variant"), meta.get("train_seed")
    base_path(parent, seed)
    if (
        card["variant"] != parent[:-1] + "3"
        or type(meta.get("step")) is not int
        or meta["step"] < 1
        or set(meta) != {"parent_variant", "train_seed", "parent", "step", "revision", "fit_card"}
    ):
        raise ValueError("invalid circuit provenance")
    return parent, seed


def inspect(root):
    """Require the exact file set, original sensory contract, and nested checksums."""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("expected a real bundle directory")
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("links and special files are not permitted")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path
    if not {"model_card.json", "SHA256SUMS"} <= set(files):
        raise ValueError("incomplete bundle")
    card = json.loads(files["model_card.json"].read_text(encoding="utf-8"))
    parent, seed = card_fields(card)
    names = expected(parent, seed)
    if set(files) != names | {"SHA256SUMS"}:
        raise ValueError("unexpected files or missing circuit components")
    hashes = {name: file_sha256(files[name]) for name in sorted(names)}
    sums = "".join(f"{h}  {name}\n" for name, h in hashes.items())
    if files["SHA256SUMS"].read_bytes() != sums.encode():
        raise ValueError("circuit bundle checksum mismatch")
    base = base_path(parent, seed)
    if (
        hashes["sensor_contract.json"] != hashes[str(base / "sensor_contract.json")]
        or hashes[str(base / "SHA256SUMS")] != card["provenance"]["parent"]
        or hashes["vectors.pt"] != card["vectors"]
    ):
        raise ValueError("inconsistent parent, contract or vectors")
    return card


@torch.no_grad()
def load_bundle(root, device="cpu", *, offline=False):
    """Unauthorised or exploratory exports may be inspected in offline tests only."""
    root = Path(root)
    card = inspect(root)
    checksum = file_sha256(root / "SHA256SUMS")
    if not offline and checksum not in RELEASES:
        raise ValueError("no deployment registration for this circuit")
    parent, seed = card_fields(card)
    circuit = load_circuit(root / "original", root / "backbones.json", parent, seed, device)
    p = circuit.policy
    frozen = frozen_fingerprint(p)
    if frozen != card["frozen"]:
        raise ValueError("mismatched frozen network")
    weights = torch.load(root / "vectors.pt", weights_only=True, map_location="cpu")
    if not isinstance(weights, dict) or set(weights) != set(PLASTIC):
        raise ValueError("expected only recurrent parameters")
    original = changes(p)
    install(p, weights)
    idx = p.core.plastic_index.cpu()
    if (
        fingerprint(changes(p)) != card["dynamics"]
        or card["dynamics"] == circuit.initial_dynamics
        or frozen_fingerprint(p) != frozen
        or not torch.equal(weights[PLASTIC[0]][idx], original[PLASTIC[0]][idx])
        or any(
            float((weights[k] - original[k]).abs().max()) > limit + 2e-5
            for k, limit in zip(PLASTIC, (1.0, 24.0, 12.0), strict=True)
        )
        or not torch.equal(p.core.weight_values().sign(), p.core.signed_fraction.sign())
        or not quiet(circuit)["eligible"]
    ):
        raise ValueError("unverified or unstable circuit update")
    # Module._apply clears the cached state, including on same-device transfers.
    runtime = Runtime(circuit).to(device).eval()
    rest = p.refresh_rest_state(full=True)
    if not rest.isfinite().all():
        raise ValueError("invalid resting state")
    return runtime, circuit.contract, card
