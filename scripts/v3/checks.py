"""Small validation helpers shared with the minimal ROS deployment image."""

import yaml
from flytrack_v3.train import sha256

from scripts.v3.registry import ROOT


def matches(row, **items):
    for key, expected in items.items():
        if row[key] != expected:
            raise ValueError(f"unexpected {key}: {row[key]!r}, expected {expected!r}")


def protocol_files(expected):
    """Check both documents before deployment without importing a training environment."""
    path = ROOT / "configs/v3/evaluation_protocol.yaml"
    if sha256(path) != expected:
        raise ValueError("expected frozen evaluation protocol")
    protocol = yaml.safe_load(path.read_text())
    if protocol.get("status") != "frozen" or protocol.get("pending"):
        raise ValueError("expected frozen evaluation protocol")
    parent = ROOT / protocol["parent"]
    if sha256(parent) != protocol["parent_sha256"]:
        raise ValueError("V2 protocol changed")
    return protocol, yaml.safe_load(parent.read_text())
