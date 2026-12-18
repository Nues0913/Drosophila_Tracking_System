"""Produce the offline trial ledger and charts from sealed episode records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.v3.direct_tables import extract, read


def require(ok, why):
    if not ok:
        raise ValueError(why)


def collect(model, world, scenario, off=1000, motion=None):
    panel = extract(model, off, world, scenario, motion)
    return [sum(r["outcome"] == "success" for r in panel), sum(r["collision"] for r in panel)]


def measure(model):
    worlds = ["wind", "v1compat"]
    normal, visible, wins, noise = 0, 0, [], []
    for w in worlds:
        s, c = collect(model, w, "normal")
        normal += s
        wins.append(s)
        visible += c
        a, b = collect(model, w, "noise")
        visible += b
        noise.append(a)
        visible += collect(model, w, "conflict")[1]
    return dict(
        wind=collect(model, "wind", "occlusion"),
        curved=collect(model, "wind", "occlusion", motion="curved"),
        wander=collect(model, "wind", "occlusion", motion="wander"),
        normal=normal,
        contacts=visible,
        visible=[*wins, *noise],
    )


def gates(values):
    b, _, a = values
    limits = dict(
        wind=[max(35, b["wind"][0] + 13), min(41, b["wind"][1] - 20)],
        curved=[max(12, b["curved"][0]), min(33, b["curved"][1])],
        wander=[max(10, b["wander"][0]), min(28, b["wander"][1])],
        normal=max(243, b["normal"] - 5),
        contacts=min(37, b["contacts"] + 15),
        visible=[x - 2 for x in b["visible"]],
        extra=b["contacts"] + 15,
    )
    checks = dict(
        success_gain=a["wind"][0] >= limits["wind"][0],
        collision_reduction=a["wind"][1] <= limits["wind"][1],
        pooled_normal=a["normal"] >= limits["normal"],
        pooled_non_occluded_contacts=a["contacts"] <= limits["contacts"],
    )
    for k in ["curved", "wander"]:
        checks[k] = a[k][0] >= limits[k][0] and a[k][1] <= limits[k][1]
    retain = {
        key: n >= m
        for key, n, m in zip(
            ("wind/normal", "v1compat/normal", "wind/noise", "v1compat/noise"),
            a["visible"],
            limits["visible"],
            strict=True,
        )
    }
    retain["pooled_contacts"] = a["contacts"] <= limits["extra"]
    return limits, checks, retain


def render(root, folder, *, preview=False):
    dataset = read(folder / "clusters.json")
    arms = dataset["arms"]
    off = dataset["holdout"]
    models = [read(root / k / "model.json") for k in arms]
    values = list(map(measure, models))
    limits, checks, retain = gates(values)
    roster = {}
    for w in ["wind", "v1compat"]:
        for g in [
            x
            for x in dataset["table"]
            if x["world"] == w
            and x["scenario"] == "occlusion"
            and x["motion"] == "pooled"
            and x["model"] == arms[-1]
        ]:
            e = g["offset"]
            key = str(e) + "-" + w

            def items(a, e=e, w=w):
                r = extract(a, e, w, "occlusion")
                return [
                    [h["outcome"], round(h["tracking_1200"] * 1200), h["event"]["status"]]
                    for h in r
                ]

            roster[key] = list(map(items, models))
            require(all(len(row) == 128 for row in roster[key]), "unexpected sample")
    new = [collect(m, "wind", "occlusion", off) for m in models]
    gain = new[-1][0] > new[1][0] and new[-1][1] <= new[1][1]
    if not preview:
        proof = read(root / "decision.json")
        ref = proof["results"][arms[-1]]
        require(
            checks == ref["six"]
            and gain == ref["replicated"]
            and retain == ref["retention"]["checks"],
            "dashboard inconsistent with sealed results",
        )
        require(proof["holdout"] == off and not proof["eligible_for_deployment"], "changed status")
        require(
            bool(proof["proposal"]) == (all(checks.values()) and all(retain.values()) and gain),
            "decision mismatch",
        )
    require(
        (arms == ["vo2", "conflict", "direct"] and off == 92400)
        or (arms == ["vo2", "conflict", "response"] and off == 93700)
        or preview,
        "unregistered comparison",
    )
    versions = {q["revision"] for q in models}
    require(len(versions) == 1, "unmatched revision")
    obj = dict(
        data=dataset,
        roster=roster,
        limits=limits,
        checks=checks,
        retention=retain,
        base=values,
        revision=versions.pop(),
        replicated=gain,
        preview=preview,
    )
    text = json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("direct_summary.html").read_text()
    require(template.count("__DATA__") == 1, "broken template")
    if arms[-1] == "response":
        template = (
            template.replace("&nbsp; E1</span>", "&nbsp; E2</span>")
            .replace("整回合搜尋", "感測反應校準")
            .replace("搜尋終點", "校準終點")
        )
    page = template.replace("__DATA__", text)
    require("https://" not in page and "http://" not in page, "external asset")
    with (folder / "index.html").open("x") as f:
        f.write(page)
    print("OFFLINE", len(page), sum(checks.values()), sum(retain.values()), gain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Display historical controls only in a marked preview",
    )
    args = parser.parse_args()
    render(args.root, args.output, preview=args.preview)
