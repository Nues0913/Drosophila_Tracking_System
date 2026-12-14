"""Cross-graph comparisons require matched episodes and GPU families."""

import pytest

from scripts.v3.trial_outcomes import across_graphs, family, rates


def test_gpu_families_are_explicit():
    assert family("NVIDIA A100-SXM4-40GB") == family("NVIDIA A100 80GB PCIe") == "A100"
    assert family("NVIDIA RTX PRO 6000 Blackwell Server Edition") == "G4"
    assert family("NVIDIA GeForce RTX 3090") == "RTX 3090"
    for name in ["T4", "H100", "RTX 3090 Ti", "L4", ""]:
        with pytest.raises(ValueError):
            family(name)


def test_distinct_parents_require_the_same_hardware_and_every_pair():
    common = dict(
        variant="VO3",
        seed=1,
        offset=1000,
        n=64,
        backend="torch",
        device="cuda:0",
        torch="x",
        world_version="v3-world-1",
        frozen_version="v3-frozen-2",
        parent_variant="VO2",
    )
    a = dict(identity=dict(common, parent="left", frozen="a"))
    b = dict(identity=dict(common, parent="right", frozen="b"))
    cell = ("wind", "wander")
    ra = {
        cell: [
            dict(
                world="wind",
                motion="wander",
                scenario=s,
                episode_seed=i,
                success=False,
                contact="target",
                collision=True,
                fixed_window_tracking=0.0,
            )
            for s in ("normal", "noise", "conflict", "occlusion")
            for i in range(64)
        ]
    }
    rb = {cell: [dict(x, contact="wall") for x in ra[cell]]}
    same = ["A100", "A100"]

    def run(devices):
        return across_graphs(a, b, ra, rb, "left", "right", devices)

    report = run(same)
    assert report["worlds"]["wind"]["wander"]["occlusion"]["range"]["outcome_transitions"] == {
        "target->wall": 64
    }
    assert rates(ra[cell])["target"] == 256
    for other in (["A100", "G4"], ["", ""], []):
        with pytest.raises(ValueError):
            run(other)
    with pytest.raises(ValueError):
        across_graphs(a, a, ra, ra, "left", "left", same)
    rb[cell][-1]["episode_seed"] = 2000
    with pytest.raises(ValueError):
        run(same)
