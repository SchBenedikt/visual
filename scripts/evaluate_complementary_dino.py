"""Independent research-only GroundingDINO complement to tiled RT-DETR.

All rules are frozen before either split is evaluated; no production change.
Phase-specific processes allow one detector resident at a time.
"""

import argparse
import gc
import hashlib
import io
import json
import random
import resource
import time
from pathlib import Path

from PIL import Image, ImageOps

from scripts import evaluate_adaptive_proposals as prior
from scripts.analyze_proposal_verifier import proposal_ceiling
from scripts.evaluate_quality import box_iou
from scripts.train_region_probe import digest, fingerprint, write_json
from visual_core.model_registry import MODELS, verify
from visual_core.source_specialization import COCO_NAMES
from visual_core.taxonomy import object_id
from visual_core.tiling import fuse, remap

SEED = 20270105
SIZES = {"validation": 16, "test": 32}
FLOOR = prior.FLOOR
OPERATING = prior.OPERATING
AGREEMENT = 0.5
LABELS = {label: object_id(label) for label in COCO_NAMES}
WEIGHT_SHA = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"


def select_images(table, annotation_data, docs):
    """Use exactly the prior frozen exclusions plus newly captured adaptive images."""
    excluded, hashes, fingerprints, references = prior.prior_references(docs)
    for path in (
        docs / "proposal-verifier-selection.json",
        docs / "adaptive-proposals/selection.json",
    ):
        previous = json.loads(path.read_text())
        references[str(path.relative_to(docs))] = digest(path)
        excluded.update(previous["excluded_image_ids"])
        for split in previous["splits"].values():
            for row in split:
                excluded.add(row["image_id"])
                hashes.add(row["sha256"])
                fingerprints.add(int(row["dhash"], 16))
    ids = table["image_id"].to_pylist()
    valid = {row["id"]: row for row in annotation_data["images"]}
    for i, image_id in enumerate(ids):
        if image_id in excluded:
            raw = table.slice(i, 1).to_pylist()[0]["image"]["bytes"]
            hashes.add(hashlib.sha256(raw).hexdigest())
            with Image.open(io.BytesIO(raw)) as im:
                fingerprints.add(fingerprint(im))
    historic = set(fingerprints)
    exclusions = sorted(excluded)
    order = [i for i, image_id in enumerate(ids) if image_id in valid and image_id not in excluded]
    random.Random(SEED).shuffle(order)
    selected = []
    splits = {}
    cursor = 0
    for split, count in SIZES.items():
        rows = []
        while len(rows) < count and cursor < len(order):
            i = order[cursor]
            cursor += 1
            row = table.slice(i, 1).to_pylist()[0]
            image_id = row["image_id"]
            raw = row["image"]["bytes"]
            sha = hashlib.sha256(raw).hexdigest()
            if image_id in excluded or sha in hashes:
                continue
            with Image.open(io.BytesIO(raw)) as im:
                if im.size != (valid[image_id]["width"], valid[image_id]["height"]):
                    raise ValueError("Unexpected public image dimensions")
                dhash = fingerprint(im)
            if any((dhash ^ old).bit_count() <= 4 for old in fingerprints):
                continue
            excluded.add(image_id)
            hashes.add(sha)
            fingerprints.add(dhash)
            selected.append(dhash)
            rows.append({"row": i, "image_id": image_id, "sha256": sha, "dhash": f"{dhash:016x}"})
        if len(rows) != count:
            raise ValueError("Insufficient disjoint images")
        splits[split] = rows
    return {
        "seed": SEED,
        "splits": splits,
        "excluded_image_ids": exclusions,
        "references": references,
        "shard_sha256": prior.SHARD_HASHES["val"],
        "annotation_sha256": prior.ANNOTATION_SHA,
        "near_duplicate_max_bits": 4,
        "minimum_dhash_distance_to_prior": min(
            (a ^ b).bit_count() for a in selected for b in historic
        ),
        "minimum_selected_dhash_distance": min(
            (a ^ b).bit_count() for i, a in enumerate(selected) for b in selected[:i]
        ),
    }


def baseline(engine, image):
    global_rows = [dict(row, source="global") for row in engine._detect(image, FLOOR)]
    tiles = prior.uniform_plan(image, global_rows)
    rows = list(global_rows)
    for tile in tiles:
        with image.crop(tile.bounds()) as crop:
            rows.extend(remap(row, tile, *image.size) for row in engine._detect(crop, FLOOR))
    return {
        "global": global_rows,
        "baseline_raw": rows,
        "baseline": fuse(rows) if tiles else rows,
    }, 1 + len(tiles)


def normalize_dino(rows, flipped=False):
    mapped = []
    unknown = 0
    for row in rows:
        name = row["label"].strip().lower()
        if name not in LABELS:
            unknown += 1
            continue
        x1, y1, x2, y2 = row["box"]
        coords = [1 - x2, y1, 1 - x1, y2] if flipped else list(row["box"])
        mapped.append(
            dict(
                row,
                box=coords,
                category=LABELS[name],
                source="dino_flip" if flipped else "dino_global",
            )
        )
    return mapped, unknown


def dino(engine, image):
    a, unknown_a = normalize_dino(engine.detect_custom(image, COCO_NAMES, FLOOR))
    with ImageOps.mirror(image) as flipped:
        b, unknown_b = normalize_dino(engine.detect_custom(flipped, COCO_NAMES, FLOOR), True)
    return {"dino_global": a, "dino_flip": b}, unknown_a + unknown_b


def same_object(a, b):
    return a["category"] == b["category"] and box_iou(a["box"], b["box"]) >= AGREEMENT


def stable_candidates(a, b):
    # Correlated model under a transformed view, not independent probability.
    return fuse(
        [
            row
            for left, right in ((a, b), (b, a))
            for row in left
            if any(same_object(row, o) for o in right)
        ]
    )


def union(base, new):
    # Strong baseline rows remain unchanged. A stronger, real native DINO
    # prediction may replace overlapping sub-operating-point RT-DETR proposals;
    # no averaging, fabricated calibration, or promotion of confidence scores.
    rows = list(base)
    for row in fuse(new):
        conflicts = [old for old in rows if same_object(old, row)]
        if not conflicts:
            rows.append(row)
        elif row["score"] >= OPERATING and all(old["score"] < OPERATING for old in conflicts):
            rows = [old for old in rows if not same_object(old, row)] + [row]
    return rows


def capture(table, groups, engine, detector):
    records = None
    timings = []
    for index, group in enumerate(groups, 1):
        raw = table.slice(group["row"], 1).to_pylist()[0]
        if (
            raw["image_id"] != group["image_id"]
            or hashlib.sha256(raw["image"]["bytes"]).hexdigest() != group["sha256"]
        ):
            raise ValueError("Frozen image changed")
        with (
            Image.open(io.BytesIO(raw["image"]["bytes"])) as original,
            original.convert("RGB") as image,
        ):
            start = time.perf_counter()
            predictions, detail = detector(engine, image)
            elapsed = time.perf_counter() - start
            if records is None:
                records = {key: [] for key in predictions}
            for key, rows in predictions.items():
                records[key].append(
                    {
                        "image_id": group["image_id"],
                        "width": image.width,
                        "height": image.height,
                        "predictions": [prior.minimal_row(row) for row in rows],
                    }
                )
        timings.append({"image_id": group["image_id"], "seconds": elapsed, "detail": detail})
        print(f"{detector.__name__} {index}/{len(groups)} elapsed={elapsed:.2f}s", flush=True)
    return records, timings


def merge_records(base, extra):
    rows = {**base, **extra, "candidate_raw": [], "candidate": [], "direct": []}
    for raw, old, a, b in zip(
        base["baseline_raw"],
        base["baseline"],
        extra["dino_global"],
        extra["dino_flip"],
        strict=True,
    ):
        if len({r["image_id"] for r in (raw, old, a, b)}) != 1:
            raise ValueError("Capture image alignment differs")
        rows["candidate_raw"].append(
            dict(raw, predictions=raw["predictions"] + a["predictions"] + b["predictions"])
        )
        rows["candidate"].append(
            dict(
                old,
                predictions=union(
                    old["predictions"], stable_candidates(a["predictions"], b["predictions"])
                ),
            )
        )
        rows["direct"].append(dict(old, predictions=union(old["predictions"], a["predictions"])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("freeze", "baseline", "dino", "report"))
    parser.add_argument("--val", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--threads", default=2, type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as pq
    import torch
    import transformers

    from visual_core.config import Settings
    from visual_core.engine import Engine

    if (
        digest(args.val) != prior.SHARD_HASHES["val"]
        or digest(args.annotations) != prior.ANNOTATION_SHA
    ):
        raise ValueError("Unverified public data revision")
    selection_path = args.out / "selection.json"
    rule_path = args.out / "frozen-rule.json"
    if args.phase == "freeze":
        data = json.loads(args.annotations.read_text())
        table = pq.read_table(args.val)
        selection = select_images(
            table, data, Path(__file__).resolve().parents[1] / "docs/benchmarks"
        )
        if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
            raise ValueError("Frozen selection would change")
        write_json(selection_path, selection)
        write_json(args.out / "annotations.json", prior.annotation_subset(data, selection))
        rule = {
            "software_sha256": digest(__file__),
            "selection_sha256": digest(selection_path),
            "annotation_sha256": digest(args.out / "annotations.json"),
            "all_categories_in_fixed_order": COCO_NAMES,
            "floor": FLOOR,
            "operating": OPERATING,
            "agreement_iou": AGREEMENT,
            "text_threshold": 0.25,
            "suppression": "strong RT-DETR untouched; weak duplicate replaced only by above-operating native DINO prediction",
            "candidate": "global and horizontally mirrored DINO same-category IoU agreement, union with baseline",
            "direct_union": "diagnostic only; not a selectable alternate",
            "gate": "same predeclared adaptive research quality gate on both splits",
            "scope": "Fixed before validation and holdout; no threshold tuning",
        }
        if rule_path.exists() and json.loads(rule_path.read_text()) != rule:
            raise ValueError("Frozen rule would change")
        write_json(rule_path, rule)
        print("Frozen", digest(selection_path), digest(rule_path), flush=True)
        return
    rule = json.loads(rule_path.read_text())
    selection = json.loads(selection_path.read_text())
    if (
        rule["software_sha256"] != digest(__file__)
        or rule["selection_sha256"] != digest(selection_path)
        or rule["annotation_sha256"] != digest(args.out / "annotations.json")
    ):
        raise ValueError("Frozen research files changed")
    if args.phase in ("baseline", "dino"):
        table = pq.read_table(args.val)
        key = "detector" if args.phase == "baseline" else "open_vocabulary"
        model_path = verify(args.models, key)
        if key == "open_vocabulary" and digest(model_path / "model.safetensors") != WEIGHT_SHA:
            raise ValueError("GroundingDINO weight checksum differs")
        engine = Engine(
            Settings(
                models=args.models, tokens={"pilot": "x" * 32}, threads=args.threads, device="cpu"
            )
        )
        if key == "open_vocabulary":
            _, processor = engine._model(key)
            prompt = ". ".join(COCO_NAMES) + "."
            token_count = len(processor.tokenizer(prompt)["input_ids"])
            if token_count > 256:
                raise ValueError(f"Prompt exceeds 256 token capacity: {token_count}")
            print("GroundingDINO prompt tokens", token_count, flush=True)
        for split, groups in selection["splits"].items():
            records, timings = capture(
                table, groups, engine, baseline if args.phase == "baseline" else dino
            )
            write_json(args.out / f"{split}-{args.phase}-rows.json", records)
            write_json(args.out / f"{split}-{args.phase}-timings.json", timings)
        write_json(
            args.out / f"{args.phase}-resources.json",
            {
                "model": MODELS[key],
                "manifest_sha256": digest(model_path / "visual-manifest.json"),
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                "threads": args.threads,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "device": "cpu",
            },
        )
        del engine, table
        gc.collect()
        return
    report = {
        "scope": "RT-DETR global+uniform vs fixed exact COCO mapping GroundingDINO corroboration. Not full Visual accuracy; AP truncated at .30 proposal floor; heterogeneous raw scores are not calibrated.",
        "rule": rule,
        "gate": "both frozen split gates",
        "enabled_in_production": False,
        "resources": {
            stage: json.loads((args.out / f"{stage}-resources.json").read_text())
            for stage in ("baseline", "dino")
        },
    }
    for split in selection["splits"]:
        base, extra = [
            json.loads((args.out / f"{split}-{stage}-rows.json").read_text())
            for stage in ("baseline", "dino")
        ]
        rows = merge_records(base, extra)
        t_base, t_dino = [
            json.loads((args.out / f"{split}-{stage}-timings.json").read_text())
            for stage in ("baseline", "dino")
        ]
        timings = [
            {
                "image_id": a["image_id"],
                "baseline_seconds": a["seconds"],
                "candidate_seconds": a["seconds"] + b["seconds"],
                "baseline_passes": a["detail"],
                "candidate_passes": a["detail"] + 2,
                "raw_detail_count": len(x["predictions"]) + len(y["predictions"]),
                "corroborated_count": len(stable_candidates(x["predictions"], y["predictions"])),
                "added_count": len(c["predictions"]) - len(d["predictions"]),
            }
            for a, b, x, y, c, d in zip(
                t_base,
                t_dino,
                extra["dino_global"],
                extra["dino_flip"],
                rows["candidate"],
                rows["baseline"],
                strict=True,
            )
        ]
        summary = prior.summarize(args.out / "annotations.json", rows, timings)
        summary["direct_union_diagnostic"] = prior.measure(
            args.out / "annotations.json", rows["direct"]
        )
        summary["dino_only"] = prior.measure(args.out / "annotations.json", rows["dino_global"])
        summary["unmapped_dino_phrases"] = sum(t["detail"] for t in t_dino)
        summary["dino_native_ceiling"] = proposal_ceiling(
            args.out / "annotations.json", rows["dino_global"]
        )
        report[split] = summary
        write_json(args.out / f"{split}-rows.json", rows)
        print(
            split,
            summary["gate"],
            {k: v["fixed_score"]["by_area"]["all"] for k, v in summary["metrics"].items()},
            flush=True,
        )
    report["both_gates_passed"] = all(report[s]["gate"]["passed"] for s in selection["splits"])
    write_json(args.out / "report.json", report)


if __name__ == "__main__":
    main()
