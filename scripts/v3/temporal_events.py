"""Measure how much steering time remained before sustained range loss.

All times refer to pre-action samples. Post-action tracking counts are aligned
with the next decision. A crossing is an event, never an episode label.
"""

import argparse
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.v3.circuit_compare import validate
from scripts.v3.circuit_io import read, write_new
from scripts.v3.odor_timing import START, STOP
from scripts.v3.phase_pairs import escapes, first_true
from scripts.v3.step2_report import check_trace, label, require, sealed_read, verify_receipt
from scripts.v3.wave2_eval import MODELS, PANELS

REVISION = "8c6d7291eae997f35c88735be60bb6692c96fb3e"
ARCHIVES = {
    "vo2": "e1032c35b95fc12aae2a5700f7b412170d93bee47f909b1ea02f763cb72579d9",
    "a3": "18328eaaf000d5570c6764597af17c9848be111ea054d697725b988e6ed3e92b",
    "bias": "659273ce1d189999b30746130e793a593641d8c482384d7b3048142869a22ffe",
    "brake": "227ed67101e8e4b72064d9bd93d09b7a3cf30bdc5350a5b1c995fe57d85b6c64",
    "conflict": "cfd68a00067654f31b3f7ed341fbb92052181c8f49c5c7c2326d9fcb0582d8a1",
    "kl60": "8764cc841a07233c61a152eefa04a8df6d1c92c72d68d8e0a05948bdf092e8c3",
}
LEADS = (10, 20, 40, 80)


def series(off):
    """Non-overlapping deviations. Confirmation requires five consecutive samples."""
    events = []
    start = 0
    while (onset := first_true(off[start:])) is not None:
        onset += start
        back = first_true(~off[onset + 5 :])
        last = None if back is None else onset + 5 + back + 4
        events.append((onset + 4, last))
        if last is None:
            break
        start = last + 1
    return events


def alignment(d, confirmation, end):
    """First second after detection, stopping at first alignment or range loss."""
    i = confirmation
    stop = min(end, i + 20)
    if i >= stop:
        return None
    b = d["bearing"][i:stop].astype(float)
    v, w = d["command"][i:stop].astype(float).T
    _, applied = d["applied"][i:stop].astype(float).T
    turn = np.sign(b)
    # Count a zero command as no correction. A positive sign alone says
    # nothing about the size of the angular error removed.
    return dict(
        n=len(b),
        correct=float(np.mean(turn * w > 0)),
        command=float(np.mean(turn * w)),
        applied=float(np.mean(turn * applied)),
        speed=float(v.mean()),
        error_deg=float(np.degrees(abs(b[0]))),
        d=float(d["d"][i]),
        gap_rate=float(-d["closing"][i]),
        steering_saturation=float(np.mean(abs(w) > 1.425)),
        detectable=float(
            np.mean((d["odor"][i:stop].max(1) > 1e-3) & (d["valid"][i:stop, 2] > 0.5))
        ),
    )


def describe(d, tracked, outcome):
    """d covers the blind period. tracked is the entire 1200-step post-action trace."""
    base = escapes(d)
    n = base["steps"]
    b = d["bearing"][:n]
    excursions = series(np.abs(b) > np.pi / 4)
    r = base["range_bin"]
    require(len(tracked) == 1200 and 0 <= n <= 600, "decision clock")
    require((excursions[0][0] - 4 if excursions else None) == base["exit_bin"], "onset drift")
    completed = []
    for i, back in excursions:
        # Decision i has not yet been executed. Only previous actions are known.
        count = int((~tracked[: START + i]).sum())
        before = back is not None and (r is None or back < r)
        early = r is not None and i < r
        eligible = bool(outcome == "too_far" and count <= 240 and early and not before)
        lead = None if r is None else r - i
        cutoff = min(n, n if r is None else r, n if back is None else back - 4)
        completed.append(
            dict(
                confirm=i,
                back=back,
                missed=count,
                before=before,
                lead=lead,
                eligible=eligible,
                within4=back is not None and back <= i + 75,
                response=alignment(d, i, cutoff),
            )
        )
    first = completed[0] if completed else None
    require((first is not None and first["within4"]) == (base["status"] == "recovered"), "4s drift")
    clock = "no_exit"
    if first:
        if r is not None and first["confirm"] >= r:
            clock = "range_by_confirmation"
        elif first["before"]:
            clock = "returned_before_range" if r is not None else "returned_without_range"
        elif r is not None:
            clock = "tie" if first["back"] == r else "no_return_before_range"
        else:
            clock = "unresolved_no_range"
    out = dict(
        outcome=outcome,
        base=base,
        clock=clock,
        excursions=len(completed),
        first=first,
        missed_early=sum(e["missed"] > 240 for e in completed),
        best_lead=max((e["lead"] for e in completed if e["eligible"]), default=None),
    )
    if first:
        out["confirmed_before"] = r is None or first["confirm"] < r
        out["in4_before"] = first["before"] and first["within4"]
    return out


def is_case(x, lead=20):
    f = x["first"]
    return bool(f and f["eligible"] and f["lead"] >= lead)


def summarize(group):
    require(group, "empty panel")
    far = [x for x in group if x["outcome"] == "too_far"]
    result = dict(
        n=len(group),
        outcomes=dict(Counter(x["outcome"] for x in group)),
        clocks=dict(Counter(x["clock"] for x in group)),
        status=dict(Counter(x["base"]["status"] for x in group)),
        far_clocks=dict(Counter(x["clock"] for x in far)),
        far_order=dict(Counter(x["base"]["order"] for x in far)),
        far_status=dict(Counter(x["base"]["status"] for x in far)),
        prior_miss_far=sum(bool(x["first"] and x["first"]["missed"] > 240) for x in far),
        eligible={str(n): sum(is_case(x, n) for x in far) for n in LEADS},
        recurrent={
            str(n): sum(x["best_lead"] is not None and x["best_lead"] >= n for x in far)
            for n in LEADS
        },
        response={},
    )
    for tag, rows in (
        ("total", group),
        ("success", [x for x in group if x["outcome"] == "success"]),
        ("far", far),
        ("opportunity", [x for x in far if is_case(x)]),
        ("collision", [x for x in group if x["outcome"] in ("both", "wall", "target")]),
    ):
        forms = [x for x in rows if x.get("confirmed_before")]
        full = [x["first"]["response"] for x in forms if x["first"]["response"]]
        result["response"][tag] = dict(
            n=len(rows),
            at_risk=len(forms),
            before=sum(x["first"]["before"] for x in forms),
            in4_before=sum(x["in4_before"] for x in forms),
            measured=len(full),
            means={k: float(np.mean([z[k] for z in full])) for k in full[0]} if full else {},
        )
    return result


def analyze(root, arm):
    path, note = verify_receipt(root, arm + "-eval")
    report = read(root / "results" / arm / "model.json")
    require(note["sha256"] == report["archive"] == ARCHIVES[arm], "evaluation substitution")
    events = {}
    with zipfile.ZipFile(path) as z:

        def fetch(name):
            return sealed_read(z, note, name)

        info = json.loads(fetch("summary.json"))
        require(
            info["arm"] == arm and info["revision"] == REVISION and info["tf32"] is False,
            "mismatched evaluation",
        )
        for offset, panel in PANELS.items():
            for world, motion in panel:
                key = f"{offset}-{world}-{motion}"
                meta = json.loads(fetch(key + "/manifest.json"))
                rows = list(map(json.loads, fetch(key + "/episodes.jsonl").splitlines()))
                require(
                    meta["offset"] == offset
                    and meta["revision"] == REVISION
                    and meta["dynamics"] == report["dynamics"]
                    and validate(meta, rows) == (world, motion),
                    "mismatched panel",
                )
                t = {
                    k: v.numpy()
                    for k, v in torch.load(
                        io.BytesIO(fetch(key + "/trace.pt")), weights_only=True, map_location="cpu"
                    ).items()
                }
                t["odor"] = np.load(io.BytesIO(fetch(key + "/odor.npy")), allow_pickle=False)
                check_trace(rows, t)
                prior = {
                    r["seed"]: r
                    for r in report["episodes"][str(offset)]
                    if r["world"] == world
                    and r["motion"] == motion
                    and r["scenario"] == "occlusion"
                }
                entries = {}
                for j, r in enumerate(rows):
                    if r["scenario"] != "occlusion":
                        continue
                    seed = r["episode_seed"]
                    d = {k: v[j, START:STOP] for k, v in t.items()}
                    result = describe(d, t["tracked"][j], label(r))
                    require(
                        prior[seed]["event"] == result["base"]
                        and prior[seed]["outcome"] == result["outcome"]
                        and seed not in entries,
                        "changed event or outcome",
                    )
                    entries[seed] = result
                require(len(entries) == len(prior) == 64, "occluded cases")
                target = events.setdefault(f"{offset}-{world}", {})
                target.update({f"{motion}-{s}": x for s, x in entries.items()})
    require(len(events) == 7 and all(len(v) == 128 for v in events.values()), "incomplete cells")
    return events


def run(root, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for arm in MODELS:
        results[arm] = analyze(root, arm)
        write_new(out / (arm + ".json"), results[arm])
        print(arm, "traces verified", flush=True)
    panels = {}
    for cell, source in results["a3"].items():
        selected = [k for k, v in source.items() if is_case(v)]
        s = panels[cell] = {}
        for arm, entries in results.items():
            panel = entries[cell]
            require(panel.keys() == source.keys(), "unpaired rollout")
            s[arm] = summarize(list(panel.values()))
            s[arm]["motions"] = {
                m: summarize([x for k, x in panel.items() if k.startswith(m + "-")])
                for m in ("curved", "wander")
            }
            s[arm]["paired_on_a3"] = dict(Counter(panel[k]["outcome"] for k in selected))
    write_new(out / "summary.json", dict(archives=ARCHIVES, panels=panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wave", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.wave, args.out)
