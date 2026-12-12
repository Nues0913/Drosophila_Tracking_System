"""Withdrawn V3 schema 1. Kept as an explicit failure for old scripts.

The historical code remains in Git. This module deliberately performs no IO
and imports no readout, even if a caller supplies a valid historical bundle.
"""

from typing import NoReturn

_RETIRED = (
    "V3 schema 1 is withdrawn: independent memory and sensor bypasses are ineligible. "
    "Use scripts.v3.circuit_export and flytrack_v3.portable for schema 2."
)


def export_bundle(backbone, head, out) -> NoReturn:
    raise RuntimeError(_RETIRED)


def load_bundle(folder, device="cpu") -> NoReturn:
    raise RuntimeError(_RETIRED)
