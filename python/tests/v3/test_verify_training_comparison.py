"""Checks for independent training-block and selection reaggregation."""

import copy

import numpy as np
import pytest

from scripts.v3.verify_training_comparison import (
    COLLECT,
    COMMIT,
    FROZEN,
    REFERENCE,
    SAMPLE,
    consistent,
    decode,
    differences,
    extract,
    groups,
    priority,
    read,
)


def example():
    rows = [[1200, 960, 0, 1, 963] for _ in range(64)]
    return dict(
        tag="conflict",
        seed=1,
        index=0,
        offset=56800,
        world="wind",
        seq=list(range(1210156800, 1210156864)),
        motion=[0, 1] * 32,
        rows=rows,
        hash=REFERENCE,
        revision=COMMIT,
        frozen=FROZEN,
        plan=SAMPLE,
        source=COLLECT,
        hidden=[40, 0, 0, 0.8],
        normal=[8, 0, 0, 0.8],
        noise=[12, 0, 0, 0.8],
        distractor=[4, 0, 0, 0.8],
    )


def test_valid():
    _, r = extract(example(), 0, "conflict", REFERENCE)
    m = example()["motion"]
    assert len(r) == len(m) == 64
    assert [groups("puff", i, 0)[1] for i in [39, 40, 47, 48, 59, 60]] == [0, 1, 1, 2, 2, 3]


@pytest.mark.parametrize(
    "key",
    [
        "seed",
        "tag",
        "index",
        "seq",
        "revision",
        "hash",
        "source",
        "world",
        "hidden",
        "noise",
        "frozen",
        "plan",
        "distractor",
        "motion",
        "normal",
    ],
)
def test_wrong_block(key):
    m = example()
    m[key] = [] if type(m[key]) is list else "other"
    with pytest.raises(ValueError):
        extract(m, 0, "conflict", REFERENCE)


@pytest.mark.parametrize(
    "bad",
    [
        [800, 700, 0, 0, 700],
        [0, 0, 1, 0, 0],
        [1200, 960, 0, 0, 960],
        [1200, 959, 0, 1, 1200],
        [1200, 1000, 3, 1, 1200],
        [1201, 1100, 0, 1, 1201],
        [1200, 1200, 0, True, 1200],
        [1200, 961, 0, 1, 960],
        [700, 401, 4, 0, 502],
        [1200, 1100, 0, 1, 1100, 11],
    ],
)
def test_bad_episode(bad):
    with pytest.raises(ValueError):
        decode(bad)


def test_categories():
    rows = [
        decode(x)
        for x in [
            [1200, 960, 0, 1, 960],
            [1100, 1000, 3, 0, 1000],
            [1200, 800, 0, 0, 959],
            [1200, 948, 0, 0, 960],
        ]
    ]
    assert [r.category for r in rows] == list(range(4))
    staged = [(rows[i], rows[(i + 1) % 4], i) for i in range(4)]
    score, matrix = differences(staged, True)
    assert [*score["change"].values()] == [0] * 9
    for kind in ["success", "far", "contact"]:
        assert score[kind] == dict(increase=1, decrease=1, exact_two_sided=1.0)
    assert np.array_equal(np.roll(np.eye(4), 1, axis=1), matrix)
    assert all(p == [0.0, 0.0] for p in score["paired_95"].values())
    assert score["reference"]["contact"] == score["reference"]["both"] == 1


def test_resample_against_direct_percentiles():
    terms = []
    strata = []
    good = decode([1200, 1000, 0, 1, 1005])
    bad = decode([900, 462, 2, 0, 531])
    far = decode([1200, 714, 0, 0, 822])
    pool = [good, bad, far]
    for i in range(43):
        g = (int(i % 3), int(i % 4))
        a = pool[(i + 1) % 3]
        b = pool[(i // 5) % 3]
        terms.append((a, b, g))
        strata.append(g)
    r, _ = differences(terms, True)
    rng = np.random.default_rng(20261218)
    matrix = np.array(
        [
            [
                b.success - a.success,
                b.contact - a.contact,
                b.far - a.far,
                (b.tracked - a.tracked) / 1200,
            ]
            for a, b, _ in terms
        ]
    )
    z = np.zeros((9999, 4))
    for g in sorted(set(strata)):
        ids = np.array([i for i, v in enumerate(strata) if v == g])
        for j in range(0, len(z), 256):
            z[j : j + 256] += matrix[rng.choice(ids, (min(256, len(z) - j), len(ids)))].sum(1)
    direct = np.percentile(z / len(terms), [2.5, 97.5], axis=0).T
    np.testing.assert_allclose(
        np.array(list(r["paired_95"].values())), direct, rtol=1.0e-11, atol=1.0e-14
    )


def test_excess_contacts_only_penalize():
    key = dict(success=7, contact=2, far=4, tracked=10983)
    delta = dict(success=4, contact=0)
    arm = {
        part: dict(candidate=key.copy(), change=delta.copy())
        for part in ["wind", "puff", "wind-wander", "normal", "noise", "visible"]
    }
    duplicate = copy.deepcopy(arm)
    assert priority("a", arm)[0] == -4
    arm["wind"]["change"]["contact"] = -4
    assert priority("a", arm) == priority("a", duplicate)
    arm["visible"]["change"]["contact"] = 2
    arm["normal"]["change"]["success"] = -1
    assert priority("a", arm)[0] == -1
    arm["noise"]["change"]["success"] = -2
    assert priority("a", arm)[0] == 1


def test_no_duplicates_or_type_coercion(tmp_path):
    p = tmp_path / "m.json"
    for text in ['{"x":1,"x":2}', '{"x":NaN}']:
        p.write_text(text)
        with pytest.raises(ValueError):
            read(p)
    assert not consistent(True, 1)
    assert not consistent(1.0, 1)
    assert not consistent([1.0, 2], [1.0, 1])
    assert not consistent({"x": 1}, {"x": 1, "y": 2})
