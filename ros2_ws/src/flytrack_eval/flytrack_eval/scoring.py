"""Circuit evaluation on the simulation clock, independent of ROS callbacks."""

import math


def paired_poses(stamps_ns, previous_ns, now_ns, start_ns, timeout_s, control_dt):
    """Require two fresh poses and never reuse either timestamp for a later sample."""
    agent, target = stamps_ns
    oldest = max(start_ns, now_ns - round(timeout_s * 1e9))
    return (
        oldest <= agent <= now_ns
        and oldest <= target <= now_ns
        and abs(agent - target) <= round(control_dt * 1e9 / 2)
        and (previous_ns is None or (agent > previous_ns[0] and target > previous_ns[1]))
    )


def planned_samples(duration_s, control_dt):
    if not all(math.isfinite(t) and t > 0 for t in (duration_s, control_dt)):
        raise ValueError("circuit scoring needs a positive duration and control period")
    return math.ceil(duration_s / control_dt)


def sample_coverage(observed, duration, elapsed, dt, terminal_collision):
    """A completed collision stops observations but cannot shorten the scoring horizon."""
    measured = min(duration, elapsed) if terminal_collision else duration
    expected = max(1, math.ceil(measured / dt))
    return measured, expected, min(1.0, observed / expected)


def fixed_score(values, planned, minimum):
    """Keep missing ticks in the denominator, including the tail after contact."""
    observed = values["samples"]
    if not 0 <= observed <= planned or planned < 1:
        raise ValueError("invalid sample count for the planned duration")
    # EpisodeMetrics computes both fractions from boolean masks of this length.
    tracked = round(values["tracked_fraction"] * observed)
    near = round(values.get("within_distance_fraction", 0.0) * observed)
    return dict(
        scoring_samples=planned,
        tracked_samples=tracked,
        within_distance_samples=near,
        tracked_fraction=tracked / planned,
        within_distance_fraction=near / planned,
        success=float(tracked / planned >= minimum and not values["collision_rate"]),
    )
