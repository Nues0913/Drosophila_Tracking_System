import pytest
from flytrack_v3.failures import contact_metrics, contact_summary, transitions


def sample(v, i, state, phase=None):
    hit = state not in ("success", "loss")
    trace = dict(
        time=[10.0],
        d=[0.338],
        bearing=[-0.25],
        command=[[0.1, -0.4]],
        applied=[[0.2, -0.2]],
        valid=[[1, 1, 0, 1]],
        closing=[0.27],
        outward=[-0.13],
    )
    return dict(
        variant=v,
        train_seed=1,
        episode_seed=i,
        scenario="occlusion",
        world="wind",
        motion="wander",
        analysis="main",
        success=state == "success",
        collision=hit,
        steps=1,
        precontact=trace,
        contact=state if hit else "none",
        contact_phase=phase,
        end_s=10.0,
    )


def test_descriptive_transitions_count_new_contacts_and_losses():
    pairs = [
        ("success", "target"),
        ("both", "loss"),
        ("target", "success"),
        ("loss", "success"),
        ("wall", "wall"),
        ("loss", "target"),
    ]
    rows = [
        sample(v, i, state)
        for i, pair in enumerate(pairs)
        for v, state in zip(("VO2", "VO3"), pair, strict=True)
    ]
    res = transitions(rows, "VO2")
    assert res["recovered_from_contact"] == 1
    assert res["new_contacts"] == 2
    assert res["new_failures"] == 1 and res["recovered_from_loss"] == 1
    assert res["replaced_loss_with_contact"] == 1
    assert res["replaced_contact_with_loss"] == 1
    assert res["table"]["wall"]["wall"] == 1
    assert sum(sum(a.values()) for a in res["table"].values()) == len(pairs)
    with pytest.raises(ValueError, match="repeated"):
        transitions(rows + rows, "VO2")
    with pytest.raises(ValueError, match="incomplete"):
        transitions(rows[1:], "VO2")
    with pytest.raises(ValueError, match="secondary"):
        transitions([dict(rows[0], analysis="speed_clamp"), *rows[1:]], "VO2")


@pytest.mark.parametrize(
    ("closing", "outward", "category"),
    [
        (0.27, -0.13, "both"),
        (-0.1, 0.2, "nonpositive"),
        (0.1, 0.05, "agent"),
        (0.1, -0.2, "target"),
    ],
)
def test_linear_closing_components(closing, outward, category):
    r = sample("VO3", 10, "target", "during")
    r["precontact"].update(closing=[closing], outward=[outward])
    res = contact_metrics(r)
    assert res["closing_components"] == category
    assert res["target_radial_m_s"] == -outward
    assert res["agent_radial_m_s"] == pytest.approx(closing + outward)
    assert res["above_requested_speed"] and res["angular_tracking_gap"]
    assert res["last_speed_excess_m_s"] == pytest.approx(0.1)


def test_risk_sets_include_clear_failures_and_respect_contact_time():
    rows = [
        sample("VO3", i, c, p)
        for i, (c, p) in enumerate(
            [
                ("loss", None),
                ("success", None),
                ("target", "before"),
                ("both", "during"),
                ("wall", "after"),
            ]
        )
    ]
    result = contact_summary(rows)
    assert result["episodes"] == 5 and result["survived"] == 2
    phases = result["phases"]
    assert [p["entered"] for p in phases.values()] == [5, 4, 3]
    assert phases["during"]["unconditional_rate"] == 0.2
    assert phases["during"]["conditional_rate"] == 0.25
    assert result["classes"]["target"]["last_valid_mask"] == {"1101": 1}
    assert "closing_components" not in result["classes"]["wall"]
    only_first = contact_summary(rows[2:3])
    assert only_first["phases"]["after"]["conditional_rate"] is None
    assert only_first["classes"]["both"]["events"] == 0
    with pytest.raises(ValueError, match="phase"):
        contact_summary([dict(rows[2], contact_phase="visible")])
