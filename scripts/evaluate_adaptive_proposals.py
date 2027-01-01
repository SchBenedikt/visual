"""Research-only bounded adaptive detail proposals on independent public COCO images.

No trained classifier, threshold selection, production option or default is changed.
All crops, scores and geometry are obtained from the pinned local RT-DETR.
"""

import argparse
import contextlib
import hashlib
import io
import json
import random
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.analyze_proposal_verifier import counts, paired_bootstrap, proposal_ceiling
from scripts.evaluate_official import coco_eval, coco_mapping, mapped_detections
from scripts.evaluate_quality import box_iou
from scripts.evaluate_region_probe_detector import ANNOTATION_SHA
from scripts.train_proposal_verifier import prior_references
from scripts.train_region_probe import SHARD_HASHES, digest, fingerprint, write_json
from visual_core.model_registry import MODELS, verify
from visual_core.tiling import Tile, area, fuse, remap, tile_grid

SEED = 20270104
SIZES = {"validation": 24, "test": 48}
FLOOR = 0.30
OPERATING = 0.50
PLANNING_THRESHOLD = 0.45
MAX_PAIRS = 2
AGREEMENT_IOU = 0.50


def select_images(table, annotation_data, docs, sizes=SIZES):
    """Exclude earlier evaluated images and known exact/near-duplicate fingerprints."""
    excluded, hashes, fingerprints, refs = prior_references(docs)
    prior = docs / "proposal-verifier-selection.json"
    previous = json.loads(prior.read_text())
    refs[prior.name] = digest(prior)
    excluded.update(previous["excluded_image_ids"])
    for split in previous["splits"].values():
        for row in split:
            excluded.add(row["image_id"])
            hashes.add(row["sha256"])
            fingerprints.add(int(row["dhash"], 16))
    valid = {row["id"]: row for row in annotation_data["images"]}
    ids = table["image_id"].to_pylist()
    for i, image_id in enumerate(ids):
        if image_id in excluded:
            raw = table.slice(i, 1).to_pylist()[0]["image"]["bytes"]
            hashes.add(hashlib.sha256(raw).hexdigest())
            with Image.open(io.BytesIO(raw)) as im:
                fingerprints.add(fingerprint(im))
    initial_references = set(fingerprints)
    order = [i for i, image_id in enumerate(ids) if image_id in valid and image_id not in excluded]
    random.Random(SEED).shuffle(order)
    prior_ids = sorted(excluded)
    selections = {}
    cursor = 0
    selected_fingerprints = []
    for split, n in sizes.items():
        chosen = []
        while len(chosen) < n and cursor < len(order):
            i = order[cursor]
            cursor += 1
            row = table.slice(i, 1).to_pylist()[0]
            image_id = row["image_id"]
            raw = row["image"]["bytes"]
            sha = hashlib.sha256(raw).hexdigest()
            if image_id in excluded or sha in hashes:
                continue
            with Image.open(io.BytesIO(raw)) as image:
                if image.size != (valid[image_id]["width"], valid[image_id]["height"]):
                    raise ValueError("Unexpected public image dimensions")
                dhash = fingerprint(image)
            if any((dhash ^ old).bit_count() <= 4 for old in fingerprints):
                continue
            excluded.add(image_id)
            hashes.add(sha)
            fingerprints.add(dhash)
            selected_fingerprints.append(dhash)
            chosen.append({"row": i, "image_id": image_id, "sha256": sha, "dhash": f"{dhash:016x}"})
        if len(chosen) != n:
            raise ValueError(f"Insufficient independent {split} images")
        selections[split] = chosen
    return {
        "schema": "visual-adaptive-detail-v1",
        "seed": SEED,
        "references": refs,
        "excluded_image_ids": prior_ids,
        "shard_sha256": SHARD_HASHES["val"],
        "annotation_sha256": ANNOTATION_SHA,
        "near_duplicate_max_bits": 4,
        "minimum_dhash_distance_to_prior": min(
            ((a ^ b).bit_count() for a in selected_fingerprints for b in initial_references),
            default=None,
        ),
        "minimum_selected_dhash_distance": min(
            (
                (a ^ b).bit_count()
                for j, a in enumerate(selected_fingerprints)
                for b in selected_fingerprints[:j]
            ),
            default=None,
        ),
        "splits": selections,
    }


def uniform_plan(image, global_rows):
    """Existing default RT-DETR tile planning, based on the .45 production rows."""
    rows = [row for row in global_rows if row["score"] >= PLANNING_THRESHOLD]
    small = not rows or any(row["uncertain"] or area(row["box"]) < 0.01 for row in rows)
    side = max(image.size)
    if side >= 900 or (side >= 480 and small):
        return tile_grid(*image.size, 384, 0.2, 9 if small else 4)
    return []


def expanded_tile(tile, width, height, scale=1.30):
    """Second view expands the same hotspot, clipped to valid original pixels."""
    w, h = tile.right - tile.left, tile.bottom - tile.top
    cw, ch = min(width, round(w * scale)), min(height, round(h * scale))
    x = min(max(0, round((tile.left + tile.right - cw) / 2)), width - cw)
    y = min(max(0, round((tile.top + tile.bottom - ch) / 2)), height - ch)
    return Tile(x, y, x + cw, y + ch)


def adaptive_plan(image, global_rows):
    """At most two distinct detail hotspots; no annotation use or semantic model."""
    width, height = image.size
    size = min(256, max(128, round(max(width, height) * 0.40)))
    tiles = tile_grid(width, height, size, 0.25, 16)
    if not tiles:
        return []
    with image.convert("L") as gray:
        gray.thumbnail((256, 256), Image.Resampling.BILINEAR)
        pixels = np.asarray(gray, dtype=np.float32) / 255
    # Mean horizontal + vertical local gradients, measured on a bounded raster.
    gy = np.abs(np.diff(pixels, axis=0, prepend=pixels[:1]))
    gx = np.abs(np.diff(pixels, axis=1, prepend=pixels[:, :1]))
    detail = gx + gy
    gh, gw = detail.shape
    hints = [
        ((row["box"][0] + row["box"][2]) / 2, (row["box"][1] + row["box"][3]) / 2)
        for row in global_rows
        if row["score"] >= FLOOR and (area(row["box"]) < 0.02 or row["uncertain"])
    ]
    edges = []
    for tile in tiles:
        x1, y1, x2, y2 = tile.normalized(width, height)
        left, top = int(x1 * gw), int(y1 * gh)
        right = min(gw, max(left + 1, round(x2 * gw)))
        bottom = min(gh, max(top + 1, round(y2 * gh)))
        texture = float(detail[top:bottom, left:right].mean())
        n = sum(x1 <= x <= x2 and y1 <= y <= y2 for x, y in hints)
        edges.append((tile, texture, min(n / 3, 1.0)))
    maximum = max((x[1] for x in edges), default=0.0)
    ranked = sorted(
        edges,
        key=lambda x: (
            -(0.6 * (x[1] / maximum if maximum else 0.0) + 0.4 * x[2]),
            x[0].top,
            x[0].left,
        ),
    )
    selected = []
    for tile, _, _ in ranked:
        context = expanded_tile(tile, width, height)
        if context == tile:
            continue
        if any(
            box_iou(tile.normalized(width, height), first.normalized(width, height)) >= 0.15
            for first, _ in selected
        ):
            continue
        selected.append((tile, context))
        if len(selected) == MAX_PAIRS:
            break
    return selected


def corroborated(fine_rows, context_rows):
    """Different crop scales must support the same nontruncated class and box.

    Keep original fine detection scores and geometry. Two crops of one model
    are correlated evidence; this is not calibrated confidence or model voting.
    """
    return [
        dict(row, source="adaptive_detail")
        for row in fine_rows
        if not row.get("edge_truncated")
        and any(
            not other.get("edge_truncated")
            and other["category"] == row["category"]
            and box_iou(row["box"], other["box"]) >= AGREEMENT_IOU
            for other in context_rows
        )
    ]


def augment(baseline, new_rows):
    """Preserve each baseline row exactly; add class-aware nonduplicate detail."""
    output = list(baseline)
    for row in fuse(new_rows):
        if any(
            existing["category"] == row["category"]
            and box_iou(existing["box"], row["box"]) >= AGREEMENT_IOU
            for existing in output
        ):
            continue
        output.append(row)
    return output


def infer(engine, image):
    started = time.perf_counter()
    global_rows = [dict(row, source="global") for row in engine._detect(image, FLOOR)]
    uniform = uniform_plan(image, global_rows)
    cache = {}
    passes = 1

    def detect_tile(tile):
        nonlocal passes
        if tile not in cache:
            with image.crop(tile.bounds()) as crop:
                cache[tile] = [remap(row, tile, *image.size) for row in engine._detect(crop, FLOOR)]
            passes += 1
        return cache[tile]

    baseline_raw = list(global_rows)
    for tile in uniform:
        baseline_raw.extend(detect_tile(tile))
    baseline = fuse(baseline_raw) if uniform else baseline_raw
    base_seconds = time.perf_counter() - started
    base_passes = passes
    pairs = adaptive_plan(image, global_rows)
    corroboration = []
    baseline_tiles = set(cache)
    for fine, context in pairs:
        a, b = detect_tile(fine), detect_tile(context)
        corroboration.extend(corroborated(a, b))
    # Count actual unique crop passes; reusing a baseline crop cannot create
    # a duplicate proposal that artificially raises the geometry oracle.
    raw_detail = [row for tile, rows in cache.items() if tile not in baseline_tiles for row in rows]
    candidate = augment(baseline, corroboration)
    total_seconds = time.perf_counter() - started
    return {
        "global": global_rows,
        "baseline_raw": baseline_raw,
        "baseline": baseline,
        "candidate_raw": baseline_raw + raw_detail,
        "candidate": candidate,
    }, {
        "baseline_seconds": base_seconds,
        "candidate_seconds": total_seconds,
        "baseline_passes": base_passes,
        "candidate_passes": passes,
        "uniform": [t.bounds() for t in uniform],
        "pairs": [[a.bounds(), b.bounds()] for a, b in pairs],
        "raw_detail_count": len(raw_detail),
        "corroborated_count": len(corroboration),
        "added_count": len(candidate) - len(baseline),
    }


def minimal_row(row):
    return {k: row[k] for k in ("kind", "category", "score", "box", "source") if k in row}


def extract(table, groups, engine):
    results = {k: [] for k in ("global", "baseline_raw", "baseline", "candidate_raw", "candidate")}
    timings = []
    for index, group in enumerate(groups, 1):
        row = table.slice(group["row"], 1).to_pylist()[0]
        raw = row["image"]["bytes"]
        if (
            row["image_id"] != group["image_id"]
            or hashlib.sha256(raw).hexdigest() != group["sha256"]
        ):
            raise ValueError("Frozen capture changed")
        with Image.open(io.BytesIO(raw)) as original, original.convert("RGB") as image:
            predictions, timing = infer(engine, image)
            for key, detector_rows in predictions.items():
                results[key].append(
                    {
                        "image_id": group["image_id"],
                        "width": image.width,
                        "height": image.height,
                        "predictions": [minimal_row(p) for p in detector_rows],
                    }
                )
        timings.append(dict(timing, image_id=group["image_id"]))
        if index % 4 == 0:
            print(
                f"{index}/{len(groups)} images; "
                f"{sum(x['candidate_passes'] for x in timings)} actual candidate passes; "
                f"{sum(x['candidate_seconds'] for x in timings):.1f}s",
                flush=True,
            )
    return results, timings


def measure(annotations, records):
    mapping = coco_mapping(json.loads(annotations.read_text())["categories"])
    detections, unmapped = mapped_detections(records, {p["image_id"]: p for p in records}, mapping)
    if unmapped:
        raise ValueError("Unexpected detector taxonomy")
    with contextlib.redirect_stdout(io.StringIO()):
        result = coco_eval(annotations, detections, [r["image_id"] for r in records], OPERATING)
    all_area = result["fixed_score"]["by_area"]["all"]
    tp, fp, fn = (all_area[k] for k in ("tp", "fp", "fn"))
    all_area["f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
    all_area["fdr"] = fp / max(1, tp + fp)
    return result


def gate(base, candidate):
    b, c = (r["fixed_score"]["by_area"] for r in (base, candidate))
    checks = {
        "two_additional_tp": c["all"]["tp"] >= b["all"]["tp"] + 2,
        "precision_nondecreasing": c["all"]["precision"] is not None
        and b["all"]["precision"] is not None
        and c["all"]["precision"] >= b["all"]["precision"],
        "recall_nondecreasing": c["all"]["recall"] >= b["all"]["recall"],
        "small_recall_nondecreasing": c["small"]["recall"] is not None
        and b["small"]["recall"] is not None
        and c["small"]["recall"] >= b["small"]["recall"],
        "ap_nondecreasing": candidate["metrics"]["AP"] >= base["metrics"]["AP"],
    }
    return {"passed": all(checks.values()), "checks": checks}


def summarize(annotations, rows, timings):
    metrics = {k: measure(annotations, rows[k]) for k in ("global", "baseline", "candidate")}
    ceilings = {k: proposal_ceiling(annotations, records) for k, records in rows.items()}
    b, bc, br = counts(annotations, rows["baseline"], OPERATING)
    c, cc, cr = counts(annotations, rows["candidate"], OPERATING)
    for key, value in (("baseline", b), ("candidate", c)):
        expected = metrics[key]["fixed_score"]["by_area"]["all"]
        if np.asarray(list(value.values())).sum(axis=0).tolist() != [
            expected[k] for k in ("tp", "fp", "fn")
        ]:
            raise ValueError("Paired matching counts disagree")
    return {
        "metrics": metrics,
        "ceilings": ceilings,
        "gate": gate(metrics["baseline"], metrics["candidate"]),
        "paired_intervals": paired_bootstrap(b, c, seed=SEED),
        "image_counts": {
            str(i): {"baseline": b[i].tolist(), "candidate": c[i].tolist()} for i in sorted(b)
        },
        "category_counts": {
            k: {
                "baseline": bc.get(k, np.zeros(3, dtype=int)).tolist(),
                "candidate": cc.get(k, np.zeros(3, dtype=int)).tolist(),
            }
            for k in sorted(set(bc) | set(cc))
        },
        "score_match_diagnostics": {"baseline": br, "candidate": cr},
        "runtime": {
            k: {
                "median": float(np.median([r[k] for r in timings])),
                "p95": float(np.percentile([r[k] for r in timings], 95)),
                "total": float(sum(r[k] for r in timings)),
            }
            for k in (
                "baseline_seconds",
                "candidate_seconds",
                "baseline_passes",
                "candidate_passes",
            )
        },
        "detail_counts": {
            k: sum(r[k] for r in timings)
            for k in ("raw_detail_count", "corroborated_count", "added_count")
        },
    }


def annotation_subset(data, selection):
    ids = {row["image_id"] for split in selection["splits"].values() for row in split}
    return {
        "info": {"description": "COCO val2017 selected bounding annotations; no images or masks"},
        "images": [
            {k: row[k] for k in ("id", "width", "height")}
            for row in data["images"]
            if row["id"] in ids
        ],
        "categories": data["categories"],
        "annotations": [
            {k: row[k] for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")}
            for row in data["annotations"]
            if row["image_id"] in ids
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if digest(args.val) != SHARD_HASHES["val"] or digest(args.annotations) != ANNOTATION_SHA:
        raise ValueError("Unverified public data revision")
    model_path = verify(args.models, "detector")
    import pyarrow.parquet as pq
    import torch
    import transformers

    from visual_core.config import Settings
    from visual_core.engine import Engine

    data = json.loads(args.annotations.read_text())
    table = pq.read_table(args.val)
    selection = select_images(
        table, data, Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
    )
    selection_path = args.out / "selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("Previously frozen image selection changed")
    write_json(selection_path, selection)
    rule = {
        "selection_sha256": digest(selection_path),
        "software_sha256": digest(__file__),
        "floor": FLOOR,
        "operating": OPERATING,
        "planning": PLANNING_THRESHOLD,
        "max_pairs": MAX_PAIRS,
        "agreement_iou": AGREEMENT_IOU,
        "scope": "Fixed before validation and held-out inference; no threshold tuning",
    }
    rule_path = args.out / "frozen-rule.json"
    if rule_path.exists() and json.loads(rule_path.read_text()) != rule:
        raise ValueError("Previously frozen proposal rule changed")
    write_json(rule_path, rule)
    write_json(args.out / "annotations.json", annotation_subset(data, selection))
    print("Frozen selection and rule", digest(selection_path), digest(rule_path), flush=True)
    engine = Engine(
        Settings(models=args.models, tokens={"pilot": "x" * 32}, threads=args.threads, device="cpu")
    )
    report = {
        "scope": "Existing global+uniform RT-DETR versus add-only adaptive details, not full Visual/hybrid accuracy. AP is measured on proposal pool truncated at .30.",
        "model": {
            "reference": MODELS["detector"],
            "manifest_sha256": digest(model_path / "visual-manifest.json"),
        },
        "rule": rule,
        "rule_sha256": digest(rule_path),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "threads": args.threads,
        "images": SIZES,
    }
    for split in ("validation", "test"):
        rows, timings = extract(table, selection["splits"][split], engine)
        write_json(args.out / f"{split}-rows.json", rows)
        write_json(args.out / f"{split}-timings.json", timings)
        report[split] = summarize(args.out / "annotations.json", rows, timings)
        print(
            split,
            report[split]["gate"],
            {k: v["fixed_score"]["by_area"]["all"] for k, v in report[split]["metrics"].items()},
            flush=True,
        )
        if split == "validation":
            # The frozen candidate is evaluated diagnostically even if this gate
            # fails; no changes/selection after seeing validation or test.
            write_json(args.out / "validation-result.json", report["validation"])
    report["enabled_in_production"] = False
    report["both_gates_passed"] = all(report[s]["gate"]["passed"] for s in ("validation", "test"))
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write_json(args.out / "report.json", report)
    print("Completed, production unchanged", report["both_gates_passed"], flush=True)


if __name__ == "__main__":
    main()
