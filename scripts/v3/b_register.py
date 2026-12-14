"""Prepare a distinct seed-1-only copy of the numerical V3 study, never edit A."""

import json
import re
import shutil

from flytrack_core.contracts import file_sha256
from flytrack_v3.circuit import BACKBONES, GRAPH, ORIGIN

from scripts.v3.b_foundation import B_FILE, B_INVENTORY, B_SOURCE, private_root, stage_proof
from scripts.v3.circuit_io import ROOT, read, write_new


def source_profile(text, registry_sha):
    """Only the three input fingerprints and two graph dimensions differ."""
    if not re.fullmatch("[a-f0-9]{64}", registry_sha):
        raise ValueError("invalid B registry digest")
    changes = [
        (BACKBONES, registry_sha),
        (GRAPH, B_SOURCE),
        (ORIGIN, B_INVENTORY),
        ("(8792, 185261)", "(8894, 190347)"),
    ]
    for old, new in changes:
        if text.count(old) != 1 or new in text:
            raise ValueError("expected an unchanged registration template")
        text = text.replace(old, new, 1)
    return text


def check_chain(model_dir):
    first = stage_proof(model_dir / "stage1/final", 1)
    second = stage_proof(model_dir / "stage2/final", 2)
    two = read(model_dir / "stage2/final/model_card.json")
    one = read(model_dir / "stage1/final/model_card.json")
    a, b = two["provenance"]["stages"]
    if one["provenance"]["stages"] != [a] or b["init_artifact_sha256"] != first:
        raise ValueError("unmatched B foundation")
    for k, n, steps in (("stage1", 736, 3002368), ("stage2", 306, 10027008)):
        history = [
            json.loads(line) for line in (model_dir / k / "metrics.jsonl").read_text().splitlines()
        ]
        if not history or history[-1]["env_steps"] != steps or len(history) < n:
            raise ValueError("unfinished B foundation")
    return first, second


def register():
    base = private_root()
    initial, final = check_chain(base)
    # The registry contains neither A weights nor additional seeds or modalities.
    out = ROOT.parent / "b-trial"
    if out.exists() or any(p.is_symlink() for p in ROOT.rglob("*")):
        raise ValueError("need fresh isolated tree without symlinks")
    shutil.copytree(ROOT, out, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    registry = out / "configs/v3/backbones.json"
    digest = write_new(registry, {"VO2": {"1": final}})
    if digest == BACKBONES or file_sha256(registry) != digest:
        raise ValueError("wrong B registry")
    source = "python/flytrack_v3/circuit.py"
    (out / source).write_text(source_profile((ROOT / source).read_text(), digest))
    # Only the two endpoint validation functions are needed for numerical evaluation.
    # Keep the repository's actual exporter and registry completely outside this profile.
    entry = out / "scripts/v3/circuit_export.py"
    validation, marker, _ = entry.read_text().partition("@torch.no_grad()\ndef compare_export(")
    if not marker or "def verify_endpoint(" not in validation or "def export(" in validation:
        raise ValueError("unrecognized endpoint validators")
    entry.write_text(
        validation
        + '\nif __name__ == "__main__":\n    raise SystemExit("B is a development-only study")\n'
    )
    if file_sha256(out / B_FILE) != B_SOURCE:
        raise ValueError("copied B graph mismatch")
    old = {f.relative_to(ROOT): file_sha256(f) for f in (ROOT / "python/flytrack_v2").rglob("*.py")}
    if not old or any(file_sha256(out / k) != v for k, v in old.items()):
        raise ValueError("V2 code changed during registration")
    row = dict(
        scope="development-only B seed 1",
        stage1=initial,
        stage2=final,
        graph=B_SOURCE,
        origin=B_INVENTORY,
        registry=digest,
        template=file_sha256(ROOT / source),
        circuit=file_sha256(out / source),
        endpoint_only=file_sha256(entry),
        immutable_v2={str(k): v for k, v in old.items()},
    )
    print("B_REGISTERED", write_new(out / "b-only.json", row), final, flush=True)


if __name__ == "__main__":
    register()
