"""Run the frozen V3 sequence transfer, paired selection and held-out study.

A completed unit is authenticated before reuse. Inspect any interrupted unit
and quarantine only that unit before retrying. All rankings must be committed
as experiment records before this program will open the held-out episodes.
"""

import argparse
import gc
import json
import time
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

import torch
from flytrack_v3.learn import sequence_data, train_memory
from flytrack_v3.train import reject_r1, sha256

from scripts.v3.collect_memory import gather
from scripts.v3.evaluate import cell, protocol_files
from scripts.v3.registry import Publisher, artifact, read, verify_sources, write_new
from scripts.v3.selection import paired_selection, ranking


def fetch_training(protocol, seed, stage):
    if stage not in (1, 2) or seed not in protocol["train_seeds"]:
        raise ValueError("unknown transfer stage or seed")
    train = protocol["training"]
    recipe = train["stages"][stage - 1]
    opts = dict(train["optimizer"], seed=train["seed_base"] + seed, device="cuda")
    return recipe, opts


def validate_stage(folder, protocol, expected, variant, seed, stage, parent):
    card = read(folder / "head/model_card.json")
    progress = read(folder / "progress.json")
    recipe, opts = fetch_training(protocol, seed, stage)
    settings = card["settings"]
    summaries = [read(folder / world / "manifest.json") for world in protocol["training"]["worlds"]]
    for item in summaries:
        meta = item["meta"]
        if (
            meta["protocol"] != expected
            or meta["seed"] != seed
            or meta["variant"] != variant[:-1] + "2"
            or meta["backbone"] != parent
            or meta["counts"] != recipe["counts"]
            or meta["demo"] != recipe["demo"]
            or meta["base"]
            != protocol["episode_seeds"]["explore"]
            + seed * protocol["episode_seeds"]["stride"]
            + recipe["offset"]
        ):
            raise ValueError("collection identity mismatch")
    if (
        [m["meta"]["world"] for m in summaries] != protocol["training"]["worlds"]
        or [m["sha256"] for m in summaries] != settings["data"][-len(summaries) :]
        or len(settings["data"]) != stage * len(summaries)
        or settings["backbone"] != parent
        or settings["recipe"] != "memory"
        or any(settings[k] != v for k, v in opts.items() if k != "epochs")
        or card["steps"] != recipe["steps"]
        or card["epochs"] != opts["epochs"]
        or card["parameters"] != protocol["training"]["parameters"]
        or progress["source"] != protocol["source"]["commit"]
        or progress["protocol"] != expected
        or progress["seed"] != seed
        or progress["variant"] != variant
        or progress["stage"] != stage
        or progress["step"] != card["steps"]
        or progress["checkpoint"] != card["checkpoint"]
        or progress["samples"] != sum(m["samples"] for m in summaries)
        or sha256(folder / "head/head.pt") != card["weights"]
        or sha256(folder / "head/checkpoint.pt") != card["checkpoint"]
    ):
        raise ValueError("inconsistent checkpoint or transfer metadata")
    return card


class Study:
    def __init__(self, root, models, legacy, expected):
        reject_r1()
        self.cfg, _ = protocol_files(expected)
        self.registry = verify_sources(self.cfg)
        self.expected = expected
        self.models = models
        self.legacy = legacy
        self.source = self.cfg["source"]["commit"]
        hw = self.cfg["hardware"]
        if (
            torch.cuda.get_device_name() != hw["gpu"]
            or str(torch.__version__) != hw["torch"]
            or torch.version.cuda != hw["cuda"]
        ):
            raise ValueError("training or evaluation device mismatch")
        self.root = Path(root).resolve()
        self.store = Publisher(self.root, expected)

    def parent(self, variant, seed):
        return artifact(self.models, self.legacy, self.cfg, self.registry, variant, seed)

    def stage_folder(self, variant, seed, stage):
        return self.root / "fit" / variant / f"s{seed}" / f"stage{stage}"

    def fit(self, variant, seed):
        artifact = self.parent(variant, seed)
        backbone = sha256(artifact / "SHA256SUMS")
        folders = []
        prior = None
        for stage in (1, 2):
            folder = self.stage_folder(variant, seed, stage)
            recipe, opts = fetch_training(self.cfg, seed, stage)
            worlds = self.cfg["training"]["worlds"]
            here = [folder / w for w in worlds]
            folders.extend(here)
            if self.store.check(folder):
                validate_stage(folder, self.cfg, self.expected, variant, seed, stage, backbone)
                prior = folder / "head"
                continue
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            folder.mkdir(parents=True, exist_ok=False)
            with (folder / "train.log").open("x", buffering=1) as log, redirect_stdout(log):
                print(variant, seed, stage, self.source, self.expected, opts, recipe)
                summaries = [
                    gather(
                        artifact,
                        path,
                        w,
                        recipe["offset"],
                        recipe["counts"],
                        head=prior,
                        demo=recipe["demo"],
                        expected=self.expected,
                    )
                    for w, path in zip(worlds, here, strict=True)
                ]
                data, base, hashes = sequence_data(
                    folders, self.cfg, self.expected, gap=opts["gap"]
                )
                if base != backbone:
                    raise ValueError("backbone changed")
                prior = folder / "head"
                card = train_memory(data, prior, backbone=backbone, hashes=hashes, **opts)
                del data
                torch.cuda.synchronize()
                wall = time.monotonic() - start
                progress = dict(
                    source=self.source,
                    protocol=self.expected,
                    variant=variant,
                    seed=seed,
                    stage=stage,
                    step=card["steps"],
                    optimizer_seed=opts["seed"],
                    checkpoint=card["checkpoint"],
                    samples=sum(row["samples"] for row in summaries),
                    seconds=wall,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                    device=torch.cuda.get_device_name(),
                )
                print(json.dumps(progress))
            write_new(folder / "progress.json", progress)
            validate_stage(folder, self.cfg, self.expected, variant, seed, stage, backbone)
            self.store.publish(folder, "fit", progress)

    def choose(self, variant):
        cfg = self.cfg
        out = self.root / "choice" / variant
        checked = self.store.check(out)
        rows = []
        hashes = {}
        params = {}
        selections = {}
        for seed in cfg["train_seeds"]:
            parent = self.parent(variant, seed)
            hashes[seed, 0] = sha256(parent / "SHA256SUMS")
            heads = []
            for stage in (1, 2):
                folder = self.stage_folder(variant, seed, stage)
                card = validate_stage(
                    folder, cfg, self.expected, variant, seed, stage, hashes[seed, 0]
                )
                hashes[seed, stage] = card["weights"]
                params[stage] = card["parameters"]
                heads.append(folder / "head")
            for w, m in product(cfg["worlds"], cfg["motions"]):
                dst = self.root / "selection" / variant / f"s{seed}" / f"{w}-{m}"
                if not self.store.check(dst):
                    if checked:
                        raise ValueError("selection data missing after choice")
                    gc.collect()
                    paired_selection(parent, heads, variant, seed, w, m, dst, self.expected)
                    self.store.publish(dst, "selection")
                body = dst / "episodes.jsonl"
                meta = read(dst / "manifest.json")
                if (
                    meta["episodes"] != sha256(body)
                    or meta["protocol"] != self.expected
                    or meta["models"] != {str(i): hashes[seed, i] for i in (0, 1, 2)}
                    or meta["source"] != self.source
                    or meta["split"] != "selection"
                    or (meta["variant"], meta["seed"], meta["world"], meta["motion"])
                    != (variant, seed, w, m)
                ):
                    raise ValueError("invalid selection metadata")
                selections[self.store.key(dst)] = meta["episodes"]
                rows.extend(json.loads(line) for line in body.read_text().splitlines())
        result = ranking(rows, variant, cfg, hashes, params)
        result.update(
            source=self.source,
            protocol=self.expected,
            validation=selections,
            models={str(s): [hashes[s, k] for k in (0, 1, 2)] for s in cfg["train_seeds"]},
        )
        if not checked:
            write_new(out / "choice.json", result)
            self.store.publish(out, "choice")
        elif read(out / "choice.json") != result:
            raise ValueError("selection decision changed")
        print("CHOICE", variant, result["selected"], result["scores"], flush=True)
        return result

    def seal(self):
        decisions = {}
        for variant in self.cfg["variants"]:
            data = self.choose(variant)
            if data["selected"] is None:
                raise ValueError(f"no eligible model for {variant}")
            decisions[variant] = sha256(self.root / "choice" / variant / "choice.json")
        folder = self.root / "seal"
        payload = dict(protocol=self.expected, source=self.source, choices=decisions)
        if not self.store.check(folder):
            write_new(folder / "seal.json", payload)
            self.store.publish(folder, "seal")
        if read(folder / "seal.json") != payload:
            raise ValueError("changed choice seal")
        return payload

    def evaluate(self, variants):
        if not self.store.check(self.root / "seal"):
            raise ValueError("complete all transfers and seal rankings first")
        seal = read(self.root / "seal/seal.json")
        cfg = self.cfg
        if (
            seal["protocol"] != self.expected
            or set(seal["choices"]) != set(cfg["variants"])
            or seal["source"] != self.source
        ):
            raise ValueError("unexpected ranking seal")
        decisions = {}
        for variant, digest in seal["choices"].items():
            folder = self.root / "choice" / variant
            if not self.store.check(folder) or sha256(folder / "choice.json") != digest:
                raise ValueError("selection document changed")
            decisions[variant] = read(folder / "choice.json")
        for seed in cfg["train_seeds"]:
            for variant in variants:
                parent = self.parent(variant, seed)
                head = None
                if variant in decisions:
                    choice = decisions[variant]
                    stage = choice["selected"]
                    if stage not in (1, 2):
                        raise ValueError("unselected stage")
                    head = self.stage_folder(variant, seed, stage) / "head"
                    if sha256(head / "head.pt") != choice["models"][str(seed)][stage]:
                        raise ValueError("selected model changed")
                for world, motion in product(cfg["worlds"], cfg["motions"]):
                    if variant == "VO-late" and (world, motion) != ("v1compat", "curved"):
                        continue
                    dst = self.root / "formal" / variant / f"s{seed}" / f"{world}-{motion}"
                    if self.store.check(dst):
                        continue
                    gc.collect()
                    torch.cuda.reset_peak_memory_stats()
                    cell(
                        artifact=parent,
                        head=head,
                        variant=variant,
                        seed=seed,
                        world=world,
                        motion=motion,
                        out=dst,
                        split="formal",
                        count=cfg["episodes_per_cell"],
                        expected=self.expected,
                        source=self.source,
                    )
                    self.store.publish(dst, "formal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "choose", "transfer", "seal", "evaluate", "audit"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--variants", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    study = Study(args.root, args.models, args.legacy, args.expected)
    cfg = study.cfg
    allowed = cfg["variants"] + (cfg["references"] if args.phase == "evaluate" else [])
    variants = args.variants or allowed
    if not set(variants) <= set(allowed) or len(set(variants)) != len(variants):
        parser.error("unknown or repeated variant")
    if args.phase == "audit":
        from scripts.v3.audit import run

        out = study.root / "audit"
        if not (study.store.out / "audit.json").exists():
            run(out, args.expected, "cuda")
            study.store.publish(out, "audit")
        study.store.check(out)
    elif args.phase == "evaluate":
        study.evaluate(variants)
    elif args.phase == "seal":
        study.seal()
    else:
        for variant in variants:
            if args.phase in ("fit", "transfer"):
                for seed in cfg["train_seeds"]:
                    study.fit(variant, seed)
            if args.phase in ("choose", "transfer"):
                study.choose(variant)
    print("FINISHED", args.phase, variants, flush=True)


if __name__ == "__main__":
    main()
