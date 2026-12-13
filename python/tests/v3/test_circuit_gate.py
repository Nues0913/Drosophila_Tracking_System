"""PPO starts only after paired retention. No formal data are used."""

from types import SimpleNamespace

import pytest

from scripts.v3 import circuit_gate as module
from scripts.v3.circuit_compare import CONDITIONS
from scripts.v3.circuit_gate import MOTIONS, WORLDS, qualification, retention


def result():
    def counts():
        return {k: dict(n=128, success=120, collision=2) for k in CONDITIONS}

    return dict(
        split="development",
        before=dict(
            variant="VO2",
            parent_variant="VO2",
            n=64,
            offset=1000,
            seed=1,
            parent="parent",
            dynamics="base",
        ),
        after=dict(variant="VO3", parent_variant="VO2", dynamics="fit"),
        worlds={
            key: dict(motions=dict.fromkeys(MOTIONS), before=counts(), after=counts())
            for key in WORLDS
        },
    )


def test_paired_retention_requires_every_world_and_both_conditions():
    data = result()
    worlds = data["worlds"]
    assert retention(data)["eligible"]
    worlds["wind"]["after"]["noise"]["success"] -= 2
    worlds["wind"]["after"]["occlusion"]["collision"] += 100
    assert retention(data)["eligible"]
    worlds["wind"]["after"]["noise"]["success"] -= 1
    worlds["v1compat"]["after"]["noise"]["success"] += 3
    assert not retention(data)["eligible"]
    with pytest.raises(ValueError):
        del worlds["wind"]["motions"]["curved"]
        retention(data)
    with pytest.raises(ValueError):
        del worlds["wind"]
        retention(data)


def test_pool_excludes_occlusion_and_includes_conflict():
    data = result()
    contact = data["worlds"]["wind"]["after"]["conflict"]
    contact["collision"] += 15
    assert retention(data)["eligible"]
    contact["collision"] += 1
    report = retention(data)
    assert report["non_occluded_episodes"] == 768
    assert report["contact_increase"] == 16
    assert not report["checks"]["pooled_contacts"]
    data["worlds"]["wind"]["after"]["normal"]["n"] -= 1
    with pytest.raises(ValueError):
        retention(data)


@pytest.mark.parametrize("parent", ["VO2", "RW2", "ER2"])
def test_wrong_checkpoint_or_absent_occlusion_cannot_unlock_ppo(monkeypatch, parent):
    data = result()
    data["before"].update(variant=parent, parent_variant=parent)
    data["after"].update(variant=parent[:-1] + "3", parent_variant=parent)
    monkeypatch.setattr(module, "compare", lambda *_: data)
    circuit = SimpleNamespace(
        parent_digest="parent",
        initial_dynamics="base",
        policy=SimpleNamespace(variant=parent),
        structural_control=parent in ("RW2", "ER2"),
    )
    card = dict(
        identity=dict(variant=parent, seed=1, frozen="frozen"),
        vectors="vector",
        dynamics="fit",
        audit=dict(
            signed_graph_unchanged=True,
            neutral=dict(
                frozen="frozen",
                dynamics="fit",
                eligible=True,
                finite_64s=True,
                neutral=[dict(end_s=64)],
            ),
        ),
        replay=dict(
            restoration_error=0,
            strata={
                k: dict(
                    before=dict(steps=7),
                    after=dict(steps=7, sequences=1),
                    rescued=dict(steps=7, sequences=1),
                    restoration_error=0,
                )
                for k in ("visible", "occluded")
            },
        ),
    )
    assert qualification(circuit, card, [], [])["gate"]["eligible"]
    other = "RW2" if parent != "RW2" else "VO2"
    data["after"]["parent_variant"] = other
    with pytest.raises(ValueError):
        qualification(circuit, card, [], [])
    data["after"]["parent_variant"] = parent
    circuit.structural_control = not circuit.structural_control
    with pytest.raises(ValueError):
        qualification(circuit, card, [], [])
    circuit.structural_control = not circuit.structural_control
    with pytest.raises(ValueError):
        qualification(circuit, {**card, "dynamics": "other"}, [], [])
    card["replay"]["strata"]["occluded"]["restoration_error"] = 0.001
    with pytest.raises(ValueError):
        qualification(circuit, card, [], [])
    del card["replay"]["strata"]["occluded"]
    with pytest.raises(ValueError):
        qualification(circuit, card, [], [])
