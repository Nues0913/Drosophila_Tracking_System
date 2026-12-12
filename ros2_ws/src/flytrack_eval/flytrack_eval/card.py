"""Read the variant and training seed the evaluator labels its episodes with (#140).

V1 uses metadata.seed. V2 and V3 use provenance.train_seed for the parent training
chain. V3 labels only circuit-only schema 2 exports.
"""

from __future__ import annotations

from flytrack_core.contracts import VARIANTS as V1_VARIANTS

V2_VARIANTS = ("VO2", "V2", "O2", "RW2", "ER2", "GRU2")


def card_identity(card) -> tuple[str, int]:
    """(variant, training seed) of a model card; ValueError for anything else."""
    if not isinstance(card, dict):
        raise ValueError("Evaluator artifact has an unsupported model card")
    if card.get("spec_version") == "v3":
        if (
            card.get("schema_version") != 2
            or card.get("architecture") != "MaleCNS-ten-DN"
            or card.get("variant") not in ("VO3", "V3", "O3")
            or not isinstance(card.get("provenance"), dict)
        ):
            raise ValueError("Evaluator artifact has an unsupported model card")
        seed = card.get("provenance", {}).get("train_seed")
        if type(seed) is not int or seed not in range(1, 6):
            raise ValueError("invalid circuit training seed")
    elif card.get("spec_version") == "v2":
        if card.get("schema_version") != 4 or card.get("variant") not in V2_VARIANTS:
            raise ValueError("Evaluator artifact has an unsupported model card")
        seed = card.get("provenance", {}).get("train_seed")
    else:
        if card.get("schema_version") != 1 or card.get("variant") not in V1_VARIANTS:
            raise ValueError("Evaluator artifact has an unsupported model card")
        seed = card.get("metadata", {}).get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(
            "Evaluator artifact model card must identify its nonnegative training seed"
        )
    return card["variant"], seed
