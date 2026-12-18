"""Collection-only candidate selection, reference preservation and final authorization."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from flytrack_v3.circuit import PLASTIC
from flytrack_v3.response_search import SAVES, STEPS, compare, plan

from scripts.v3.response_eval import HOLDOUT, MODELS, PANELS
from scripts.v3.response_train import check_weights, decide


def item(t):
    y = np.zeros((8, 64, 5), dtype=np.int16)
    y[:] = [1200, 850, 0, 0, 900]
    y[:, :10] = [1200, 1060, 0, 1, 1110]
    y[:, 32:40] = [810, 710, 1, 0, 760]
    y[:, 40:] = [1200, 1140, 0, 1, 1150]
    w, i = plan(t)
    return dict(
        step=t, world=w, offset=i, motion=(np.arange(64) % 2).astype("int16"), rows=y, seconds=1.1
    )


def archive(source):
    return [
        {**q, "rows": torch.from_numpy(q["rows"]), "motion": torch.from_numpy(q["motion"])}
        for q in source
    ]


def test_does_not_select_an_arm_per_world_or_per_episode():
    cohort = [item(t) for t in range(1, STEPS + 1)]
    for q in cohort:
        q["rows"][3, 10:14] = [1200, 1100, 0, 1, 1100]
        if q["world"] == "v1compat":
            q["rows"][1, 10:30] = [1200, 1100, 0, 1, 1100]
    selected = compare(cohort)
    assert selected["winner"] == 3
    assert selected["comparisons"]["wind"]["hidden"]["n"] == 1920
    assert selected["comparisons"]["v1compat"]["hidden"]["n"] == 640
    choices = decide(archive(cohort))
    assert [r["step"] for r in choices] == list(SAVES)
    assert choices[-1] == selected
    assert len({q["offset"] + i for q in cohort for i in range(64)}) == 64 * STEPS
    assert len(PANELS) == 9 and sum(map(len, PANELS.values())) == 34 and HOLDOUT == 93700
    assert MODELS == ("vo2", "conflict", "response")


def test_penalizes_seen_hazards_even_as_hidden_success_improves():
    cohort = [item(t) for t in range(1, 21)]
    for q in cohort:
        y = q["rows"]
        y[2, 10:13] = [1200, 1080, 0, 1, 1120]
        y[4:6, 10:14] = [1200, 1080, 0, 1, 1120]
        y[4, 48:59] = [810, 700, 2, 0, 760]
        y[5, 14:28] = [850, 621, 1, 0, 652]
        # Fewer collisions yet no extra successful episodes.
        y[6, 32:40] = [1200, 710, 0, 0, 810]
    selection = compare(cohort)
    assert selection["winner"] == 2
    assert selection["scores"][0] == 0 and selection["scores"][2] > 0
    assert selection["comparisons"]["wind"]["noise"]["lost"][4] == 165


def test_wrong_split_or_impossible_sample_fails_closed():
    c = [item(t) for t in range(1, 21)]
    for bad in (0, 21, 19):
        with pytest.raises(ValueError, match="boundary"):
            compare((c + [item(21)])[:bad])
    c[3]["world"] = "wind"
    with pytest.raises(ValueError, match="collection"):
        compare(c)
    c[3] = item(4)
    c[-1]["rows"][3, 1, 2] = 2
    with pytest.raises(ValueError):
        compare(c)
    c[-1] = item(20)
    c[-1]["offset"] = 1000
    with pytest.raises(ValueError, match="collection"):
        decide(archive(c))


def test_discretionary_non_core_values_not_allowed():
    ref = {k: torch.zeros(n) for k, n in zip(PLASTIC, (3, 1, 2), strict=True)}
    core = SimpleNamespace(
        plastic_index=torch.tensor([2]),
        plastic_lo=torch.tensor([0.225]),
        plastic_hi=torch.tensor([1.0]),
    )
    check_weights(core, ref, ref, ref)
    for key, item in [
        ("log_std", torch.zeros(2)),
        ("core.bias", torch.ones(2)),
        (PLASTIC[2], torch.tensor([1.0, float("nan")])),
        (PLASTIC[0], torch.tensor([0.1, 0.2, 0.11])),
        (PLASTIC[1], torch.tensor([1.5])),
    ]:
        with pytest.raises(ValueError):
            check_weights(core, ref, ref, {**ref, key: item})
