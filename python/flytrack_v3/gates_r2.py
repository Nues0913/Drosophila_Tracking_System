"""Round 2 paired gates. The caller supplies a positive allowed loss in fractions."""

import math

from flytrack_v2.eval.stats import paired_comparison


def noninferiority(name, candidate, reference, *, margin, **settings):
    if type(margin) not in (int, float) or not math.isfinite(margin) or not 0 < margin <= 1:
        raise ValueError("expected a positive noninferiority margin in (0, 1]")
    comparison = paired_comparison(
        name, candidate, reference, "noninferiority", margin=margin, **settings
    )
    if not comparison.threshold < 0 or comparison.threshold != -margin:
        raise ValueError("invalid noninferiority threshold")
    return comparison
