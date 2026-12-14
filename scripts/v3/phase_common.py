"""Isolated, seed-1, no-learning mechanisms. Only an authenticated A or B endpoint may run."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import GRAPH, changes, fingerprint, frozen_fingerprint, load_circuit
from flytrack_v3.deterministic import disable_tf32
from flytrack_v3.lesions import Perturbation

from scripts.v3.b_foundation import B_SOURCE
from scripts.v3.circuit_audit import REGISTRY
from scripts.v3.circuit_fit import restore_vectors
from scripts.v3.circuit_io import read
from scripts.v3.circuit_world import episode_numbers, settings
from scripts.v3.odor_timing import CELLS
from scripts.v3.phase_match import CONTROL_SEEDS

MODELS = ("av", "ap", "a3", "bv", "bp")
SPEEDS = {"v18": 0.18, "v20": 0.20, "v22": 0.22}
TIMING = ("intact", "sham", "speed_lag", "turn_lag", *SPEEDS)
N = 64
A_GRAPH = "f14ae59534f60bf4dafeaafa1c41ef50a8fb8be7a211054864158b43bce391d1"
PREFIX = "phase1-r1"


def numbers(kind, cell, smoke=False):
    if kind not in ("closed", "probe") or not 0 <= cell < len(CELLS):
        raise ValueError("invalid interval")
    offset = (53500 if kind == "closed" else 54500) + 100 * cell
    if smoke:
        offset += 4000
    return episode_numbers(settings()[0], "mechanism", 1, offset, 2 if smoke else N)


def arms(model, block):
    if model not in MODELS:
        raise ValueError("unregistered model")
    if block == "baseline":
        return TIMING[:2] if model == "bv" else TIMING
    if block not in ("silence", "cut") or model != "bp":
        raise ValueError("intervention outside the registered B endpoint")
    return (block, *(f"{block}_{s}" for s in CONTROL_SEEDS), f"{block}_restore")


def identity(p):
    return {"frozen": frozen_fingerprint(p), "dynamics": fingerprint(changes(p))}


def check_frozen(p, initial):
    if (
        p.training
        or torch.is_grad_enabled()
        or any(q.requires_grad or q.grad is not None for q in p.parameters())
        or identity(p) != initial
        or torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32
    ):
        raise ValueError("frozen endpoint or precision changed")


def digest_json(raw):
    return hashlib.sha256(
        json.dumps(raw, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def checked_files(root):
    root = Path(root)
    if (
        file_sha256(root / "manifest.json")
        != "8309cebc0ab7e3d2f53c061c667b4e16bab776d30406c20544dc425cfa15bf63"
    ):
        raise ValueError("wrong registered study manifest")
    manifest = read(root / "manifest.json")
    for k, h in manifest.items():
        if ".." in Path(k).parts or Path(k).is_absolute() or file_sha256(root / k) != h:
            raise ValueError("unverified input " + k)
    return manifest


@torch.no_grad()
def endpoint(root, model, device):
    if model not in MODELS:
        raise ValueError("unknown endpoint")
    root = Path(root)
    manifest = checked_files(root)
    disable_tf32()
    family = model[0].upper()
    if GRAPH != (B_SOURCE if family == "B" else A_GRAPH):
        raise ValueError("use the graph-specific isolated runtime")
    circuit = load_circuit(root / family, REGISTRY, "VO2", 1, device)
    p = circuit.policy
    if model not in ("av", "bv"):
        card = restore_vectors(circuit, root / "updates" / model)
        if (
            card["step"] != 306
            or card["identity"]["seed"] != 1
            or card["identity"]["world_version"] != "v3-world-1"
            or card["identity"]["frozen_version"] != "v3-frozen-2"
            or card["actor_steps"] != 9152
            or card["critic_steps"] != 9792
            or not card["audit"]["signed_graph_unchanged"]
            or not card["privilege_check"]["privileged_removed"]
            or card["privilege_check"]["action_error"] != 0
            or any(card[k]["restoration_error"] != 0 for k in ("replay", "stage1_replay"))
        ):
            raise ValueError("ineligible PPO endpoint")
    p.eval().requires_grad_(False)
    p.refresh_rest_state(full=True)
    initial = identity(p)
    check_frozen(p, initial)
    if initial["frozen"] != circuit.initial_frozen:
        raise ValueError("frozen tensor mismatch")
    match = read(root / "matched.json")
    if model == "bp" and (
        match["dynamics"] != initial["dynamics"]
        or match["graph"] != GRAPH
        or match["parent"] != circuit.parent_digest
    ):
        raise ValueError("wrong B preflight")
    return (
        p,
        dict(
            model=model,
            graph=GRAPH,
            parent=circuit.parent_digest,
            parameters=initial,
            manifest=digest_json(manifest),
            study=PREFIX,
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name() if torch.device(device).type == "cuda" else "cpu",
        ),
        match,
    )


def operator(p, model, name, match):
    if name == "sham":
        return Perturbation.create(p)
    if name in TIMING:
        return None
    if model != "bp":
        raise ValueError("B-only lesion")
    block = name.split("_")[0]
    idx = arms(model, block).index(name)
    if idx == 4:
        # Removing the laboratory mask restores the immutable graph, including its initial state.
        return Perturbation.create(p)
    if block == "silence":
        cells = match["nodes"] if idx == 0 else match["cell_controls"][idx - 1]["nodes"]
        if len(cells) != 102 or len(set(cells)) != 102:
            raise ValueError("incomplete population")
        return Perturbation.create(p, silence=np.asarray(cells))
    fb = match["feedback"]
    if fb["status"] != "matched" or [q["seed"] for q in fb["controls"]] != list(CONTROL_SEEDS):
        raise ValueError("insufficient cross-type controls")
    targets = np.asarray(fb["targets"])
    cut = targets if idx == 0 else np.asarray(fb["controls"][idx - 1]["slots"])
    if np.intersect1d(cut, fb["retained_reverse"]).size:
        raise ValueError("reverse edge removed")
    return Perturbation.create(p, cut=cut, matched_to=targets if idx else None)
