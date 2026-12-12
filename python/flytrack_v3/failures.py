"""Descriptive paired outcomes and closing motion from already verified episode records.

A radial component is a geometric measurement before a command. Its sign does
not establish fault. No data from this module enters the policy or gate tests.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import mean, median

STATES = ("success", "loss", "target", "wall", "both")
SLICES = ("before", "during", "after")
TOL = 1e-6


def state(row):
    if row["collision"]:
        if row["success"] or row["contact"] not in STATES[2:]:
            raise ValueError("invalid collision label")
        return row["contact"]
    if row["contact"] != "none":
        raise ValueError("invalid clear label")
    return "success" if row["success"] else "loss"


def transitions(rows, reference, challenger="VO3"):
    """Report all five mutually exclusive outcomes on the same trials."""
    if reference == challenger:
        raise ValueError("identical variants")
    pairs = defaultdict(dict)
    for r in rows:
        if r["analysis"] != "main":
            raise ValueError("secondary rows cannot enter a paired outcome table")
        if r["variant"] not in (reference, challenger):
            continue
        key = tuple(r[k] for k in ("train_seed", "world", "motion", "scenario", "episode_seed"))
        if r["variant"] in pairs[key]:
            raise ValueError("repeated pair member")
        pairs[key][r["variant"]] = state(r)
    if not pairs or any(set(p) != {reference, challenger} for p in pairs.values()):
        raise ValueError("incomplete pairing")
    counts = Counter((p[reference], p[challenger]) for p in pairs.values())
    return dict(
        reference=reference,
        candidate=challenger,
        pairs=len(pairs),
        table={a: {b: counts[a, b] for b in STATES} for a in STATES},
        recovered_from_contact=sum(counts[a, "success"] for a in STATES[2:]),
        replaced_contact_with_loss=sum(counts[a, "loss"] for a in STATES[2:]),
        replaced_loss_with_contact=sum(counts["loss", a] for a in STATES[2:]),
        new_contacts=sum(counts[a, b] for a in STATES[:2] for b in STATES[2:]),
        new_failures=sum(counts["success", a] for a in STATES[1:]),
        recovered_from_loss=counts["loss", "success"],
    )


def contact_metrics(row):
    if state(row) not in STATES[2:]:
        raise ValueError("not a contact episode")
    t = row["precontact"]
    if len(t["command"]) != min(20, row["steps"]) or not t["command"]:
        raise ValueError("incomplete commands")
    cmd, turn = t["command"][-1]
    speed, omega = t["applied"][-1]
    target = -t["outward"][-1]
    closing = t["closing"][-1]
    agent = closing - target
    if abs(agent) > 0.50001 or t["d"][-1] < 0:
        raise ValueError("invalid approach components")
    # Transverse encounters or last-step changes can produce nonpositive
    # pre-command closing even though the post-command substep makes contact.
    motion = "nonpositive"
    if closing > TOL:
        if agent > TOL and target > TOL:
            motion = "both"
        else:
            motion = "agent" if agent > TOL else "target"
    return dict(
        end_s=row["end_s"],
        contact=row["contact"],
        phase=row["contact_phase"],
        steps=row["steps"],
        last_distance_m=t["d"][-1],
        last_abs_bearing_deg=abs(math.degrees(t["bearing"][-1])),
        last_closing_m_s=closing,
        agent_radial_m_s=agent,
        target_radial_m_s=target,
        closing_components=motion,
        mean_last_four_closing_m_s=mean(t["closing"][-4:]),
        last_command_m_s=cmd,
        last_speed_m_s=speed,
        last_speed_excess_m_s=max(0.0, speed - cmd),
        last_angular_error_rad_s=abs(turn - omega),
        above_requested_speed=speed > cmd + TOL,
        angular_tracking_gap=abs(turn - omega) > TOL,
        valid_mask=[bool(v) for v in t["valid"][-1]],
    )


def contact_summary(rows):
    """Separate contacts by source, with the denominator for each timing risk set."""
    if not rows or any(r["scenario"] != "occlusion" for r in rows):
        raise ValueError("requires an occlusion block")
    events = [contact_metrics(r) for r in rows if r["collision"]]
    risk = len(rows)
    phases = {}
    for phase in SLICES:
        contacts = [e for e in events if e["phase"] == phase]
        n = len(contacts)
        if n > risk:
            raise ValueError("invalid timing partition")
        phases[phase] = dict(
            entered=risk,
            events=n,
            unconditional_rate=n / len(rows),
            conditional_rate=n / risk if risk else None,
            contact=dict(Counter(e["contact"] for e in contacts)),
        )
        risk -= n
    if risk + len(events) != len(rows):
        raise ValueError("inconsistent contact phase")
    classes = {}
    for source in STATES[2:]:
        block = [e for e in events if e["contact"] == source]
        totals = dict(
            events=len(block),
            above_requested_speed=sum(e["above_requested_speed"] for e in block),
            angular_tracking_gap=sum(e["angular_tracking_gap"] for e in block),
            last_valid_mask=dict(
                Counter("".join(str(int(v)) for v in e["valid_mask"]) for e in block)
            ),
        )
        if source in {"target", "both"}:
            totals["closing_components"] = dict(Counter(e["closing_components"] for e in block))
        fields = [
            "last_command_m_s",
            "last_speed_m_s",
            "last_speed_excess_m_s",
            "last_angular_error_rad_s",
        ]
        if source in {"target", "both"}:
            fields += [
                "last_distance_m",
                "last_abs_bearing_deg",
                "last_closing_m_s",
                "agent_radial_m_s",
                "target_radial_m_s",
                "mean_last_four_closing_m_s",
            ]
        totals["median"] = {k: median(e[k] for e in block) if block else None for k in fields}
        classes[source] = totals
    return dict(episodes=len(rows), survived=risk, phases=phases, classes=classes)


def summarize(rows, cfg):
    primary = [r for r in rows if r["analysis"] == "main"]
    result = {}
    for motion in ("all", *cfg["motions"]):
        chosen = [
            r
            for r in primary
            if r["world"] == "wind"
            and r["scenario"] == "occlusion"
            and (r["motion"] == motion or motion == "all")
        ]
        result[motion] = dict(
            transition={v: transitions(chosen, v) for v in ("VO2", "V3")},
            contacts={
                v: contact_summary([r for r in chosen if r["variant"] == v])
                for v in [*cfg["variants"], "VO2"]
            },
        )
    return result
