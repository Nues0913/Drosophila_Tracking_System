"""Exact six-gate deficits in a relaxed episode-count problem. No actor calls.

Condition on identical episode identities and a specified reference. A free
change can turn one failure into a collision-free success, without disturbing
any other episode. Thus these are necessary counts, not proposed policies.
"""

import argparse
import hashlib
import json
from bisect import bisect_left, bisect_right
from pathlib import Path

MOTIONS = ("curved", "wander")
MODELS = ("vo2", "conflict", "barrier", "pathwise", "impulse")
VO2 = ((12, 10), (33, 28), 248, 22)
TARGET = (12, 10)
TOTAL = 35
CAP = 41
TICKS = (0, 5, 10, 20, 40, 60, 80, 100, 120, 140, 160, 200, 240, 480, 960)


def require(value, message):
    if not value:
        raise ValueError(message)


def changes(success, contacts, goals, caps, total, cap):
    """Minimum changed episodes for pooled and per-motion successes AND contacts."""
    rows = list(zip(success, contacts, goals, caps, strict=True))
    minima = [max(0, g - s, c - h) for s, c, g, h in rows]
    # First exploit the overlap between adding a success and removing a hit.
    avoided = sum(min(n, c) for n, c in zip(minima, contacts, strict=True))
    extra = max(0, sum(contacts) - cap - avoided)
    return max(total - sum(success), sum(minima) + extra)


def margin(deficits, success, contacts, goals, total):
    """For fixed contact identities, minimum extra tracked frames of non-hits.

    Also bound how many original hits must end in success if gains in each
    non-hit are capped. All previously successful episodes may stay successful.
    """
    need = [max(0, g - s) for g, s in zip(goals, success, strict=True)]
    pooled = max(0, total - sum(success))
    picked, remaining = [], []
    possible = True
    frontier = {}
    for costs, n in zip(deficits, need, strict=True):
        require(
            costs == sorted(costs) and all(0 < v <= 960 for v in costs),
            "bad tracking margin",
        )
        picked.extend(costs[:n])
        remaining.extend(costs[n:])
        possible &= n <= len(costs)
    picked.extend(sorted(remaining)[: max(0, pooled - len(picked))])
    for x in TICKS:
        affordable = [bisect_right(costs, x) for costs in deficits]
        local = [max(0, n - u) for n, u in zip(need, affordable, strict=True)]
        count = max(sum(local), pooled - sum(affordable))
        feasible = count <= sum(contacts) and all(
            k <= c for k, c in zip(local, contacts, strict=True)
        )
        frontier[str(x)] = count if feasible else None
    return dict(
        min_contact_to_success=frontier,
        fixed_contacts_success_only=(
            dict(
                extra_tracked_steps=sum(picked),
                max_extra_tracked_steps=max(picked, default=0),
                per_episode=sorted(picked),
            )
            if possible and len(picked) >= pooled
            else None
        ),
    )


def panel(rows):
    keys = {(r["seed"], r["world"], r["motion"], r["scenario"]) for r in rows}
    require(len(keys) == len(rows) == 1024, "bad development grid")
    for r in rows:
        n = r["steps"]
        hit = round(1200 * r["tracking_1200"])
        ok = r["outcome"] == "success"
        require(
            0 < n <= 1200
            and (n == 1200 or r["collision"])
            and 0 <= hit <= n
            and abs(hit - 1200 * r["tracking_1200"]) < 1e-7
            and ok == (not r["collision"] and hit >= 960),
            "bad episode",
        )
    wind = [r for r in rows if r["world"] == "wind" and r["scenario"] == "occlusion"]
    groups = [[r for r in wind if r["motion"] == m] for m in MOTIONS]
    normal = [r for r in rows if r["scenario"] == "normal"]
    visible = [r for r in rows if r["scenario"] != "occlusion"]
    require([len(g) for g in (*groups, normal, visible)] == [64, 64, 256, 768], "bad group sizes")

    def wins(g):
        return sum(r["outcome"] == "success" for r in g)

    def hits(g):
        return sum(r["collision"] for r in g)

    counts = tuple(map(wins, groups)), tuple(map(hits, groups)), wins(normal), hits(visible)
    return keys, counts, hits(normal), groups


def assess(rows, curves):
    _, (success, contacts, normal, visible), normal_hits, groups = panel(rows)
    # The replayed VO2 exactly matches the locked integer thresholds.
    base = changes(success, contacts, TARGET, VO2[1], TOTAL, CAP)
    d = max(0, 243 - normal)
    other = d + max(0, visible - 37 - min(d, normal_hits))
    deficits = [
        sorted(
            960 - round(1200 * r["tracking_1200"])
            for r in g
            if not r["collision"] and r["outcome"] != "success"
        )
        for g in groups
    ]
    data = margin(deficits, success, contacts, TARGET, TOTAL)
    collisions = [sorted(r["steps"] for r in g if r["collision"]) for g in groups]
    upper = [curves[m]["exact"]["upper"] for m in MOTIONS]
    for g, arr, last in zip(groups, upper, success, strict=True):
        # If a trace has H hits before termination, miss 241 can occur as
        # early as 241, and no later than H+241 if enough misses occurred.
        # A collision terminates eligibility even if miss 241 never occurs.
        windows = []
        for r in g:
            n = r["steps"]
            hit = round(1200 * r["tracking_1200"])
            stop = n if r["collision"] else 1201
            earliest = min(stop, 241 if n - hit >= 241 else 1201)
            windows.append((min(stop, hit + 241), earliest))
        require(
            len(arr) == 1201
            and all(type(n) is int for n in arr)
            and arr[0] == 64
            and arr[-1] == last
            and sorted(arr, reverse=True) == arr,
            "wrong survival curve",
        )
        # Give the earliest deadline the first still feasible slot. If a
        # later deadline had that slot, the two assignments can be swapped.
        # Survivors get a sentinel strictly beyond the final observation.
        exits = [t for t in range(1, 1201) for _ in range(arr[t - 1] - arr[t])]
        exits.extend([1201] * last)
        for latest, earliest in sorted(windows):
            j = bisect_left(exits, earliest)
            require(j < len(exits) and exits[j] <= latest, "impossible loss timing")
            exits.pop(j)
    cost = []
    for t in range(1201):
        possible = [u[t] for u in upper]
        hits = [bisect_right(failed, t) for failed in collisions]
        require(all(a + b <= 64 for a, b in zip(possible, hits, strict=True)), "double count")
        cost.append(changes(possible, hits, TARGET, VO2[1], TOTAL, CAP))
    require(cost == sorted(cost) and cost[0] == 0 and cost[-1] == base, "nonmonotone deficit")
    return dict(
        min_changed_outcomes=base + other,
        min_nonoccluded_changes=other,
        min_wind_occlusion_changes=base,
        wind_changes_before_vision=cost[760],
        wind_last_decisions=[bisect_right(cost, j) - 1 for j in range(base)],
        wind_contact_identities_can_stay=(
            data["fixed_contacts_success_only"] is not None
            and sum(contacts) <= CAP
            and all(c <= h for c, h in zip(contacts, VO2[1], strict=True))
        ),
        **data,
    )


def run(folder):
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    verdict = json.loads((folder / "decision.json").read_text())
    pairs = json.loads((folder / "comparisons.json").read_text())
    rescue = json.loads((folder / "rescue.json").read_text())["models"]
    require(
        verdict["holdout"] == 98300 and set(verdict["models"]) == set(MODELS),
        "different registration",
    )
    out = {}
    for name in MODELS:
        f = folder / name / "model.json"
        model = json.loads(f.read_text())
        require(
            digest(f) == pairs["models"][name]
            and model["revision"] == verdict["revision"]
            and model["arm"] == name
            and model["archive"] == rescue[name]["archive"],
            "unmatched source",
        )
        rows = model["episodes"]["1000"]
        keys, counts, _, _ = panel(rows)
        if name == "vo2":
            require(counts == VO2, "different relative criteria")
            first = keys
        require(first == keys, "unpaired development grid")
        result = out[name] = assess(rows, rescue[name])
        if name != "vo2":
            require(
                (result["min_changed_outcomes"] == 0) == verdict["models"][name]["passed"],
                "disagreement with locked acceptance",
            )
        print(name, result["min_changed_outcomes"], result["wind_changes_before_vision"])
    return dict(
        scope="Offset 1000, seed 1. Count relaxation only. No rescoring or actor selection.",
        units="20 frames/s. Min collision-to-success is conditional on the non-contact gain cap.",
        decision=digest(folder / "decision.json"),
        revision=verdict["revision"],
        models=out,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = run(args.results)
    with args.out.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
