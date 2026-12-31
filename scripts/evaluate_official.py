"""Evaluate frozen detections with official COCO/LVIS APIs; export Open Images CSV.

Only an explicit, exact taxonomy mapping is used. Datasets and source images stay
local. The resulting AP describes the chosen image IDs, not the entire benchmark.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import resource
import sys
import time
from collections import Counter
from pathlib import Path

from visual_core.source_specialization import COCO_NAMES


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def sample_ids(images, n, seed):
    """Independent of annotation density, category and detections."""
    ids = sorted(image["id"] for image in images)
    if n < 1 or n > len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Invalid image sample")
    return sorted(random.Random(seed).sample(ids, n))


def coco_mapping(categories):
    from visual_core.taxonomy import object_id

    official = {row["name"]: row["id"] for row in categories}
    if not set(COCO_NAMES) <= official.keys():
        raise ValueError("Expected all 80 official COCO categories")
    mapping = {object_id(name): official[name] for name in COCO_NAMES}
    if len(mapping) != len(COCO_NAMES):
        raise ValueError("Ambiguous taxonomy mapping")
    return mapping


def mapped_detections(records, image_map, mapping):
    """Normalized xyxy -> official COCO/LVIS pixel xywh. Do not invent labels."""
    result = []
    unmapped = Counter()
    for record in records:
        image_id = record["image_id"]
        width, height = image_map[image_id]["width"], image_map[image_id]["height"]
        for p in record["predictions"]:
            if p.get("kind") != "object" or p.get("box") is None:
                continue
            category = p["category"]
            if category not in mapping:
                unmapped[category] += 1
                continue
            box = p["box"]
            score = p["score"]
            if len(box) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in box):
                raise ValueError("Invalid normalized box")
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid score")
            x1, y1, x2, y2 = box
            if x1 >= x2 or y1 >= y2:
                raise ValueError("Empty detection box")
            result.append(
                {
                    "image_id": image_id,
                    "category_id": mapping[category],
                    "bbox": [x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height],
                    "score": score,
                }
            )
    return result, dict(sorted(unmapped.items()))


def mapped_mask_detections(records, image_map, mapping):
    """Actual original-raster masks only; never turn a detection box into a mask."""
    import numpy as np
    from pycocotools import mask as mask_utils

    from scripts.evaluate_quality import validate_mask

    result = []
    missing = 0
    unmapped = Counter()
    for record in records:
        image_id = record["image_id"]
        im = image_map[image_id]
        for p in record["predictions"]:
            if p.get("kind") != "object" or p.get("box") is None:
                continue
            if p["category"] not in mapping:
                unmapped[p["category"]] += 1
                continue
            if p.get("mask") is None:
                missing += 1
                continue
            mask = p["mask"]
            if not isinstance(mask, dict) or mask.get("source") != "original_image":
                raise ValueError(
                    "Official mask evaluation requires original-image masks, not previews"
                )
            validate_mask(mask, [im["width"], im["height"]])
            # Visual masks use row-major RLE; COCO compressed RLE uses column-major.
            pixels = (
                np.repeat(np.arange(len(mask["counts"])) % 2, mask["counts"])
                .reshape(im["height"], im["width"])
                .astype(np.uint8)
            )
            encoded = mask_utils.encode(np.asfortranarray(pixels))
            encoded["counts"] = encoded["counts"].decode("ascii")
            if not math.isfinite(p["score"]) or not 0 <= p["score"] <= 1:
                raise ValueError("Invalid mask detection score")
            result.append(
                {
                    "image_id": image_id,
                    "category_id": mapping[p["category"]],
                    "segmentation": encoded,
                    "score": p["score"],
                }
            )
    if not result:
        raise ValueError("Mask AP not measured: no explicit original-image masks supplied")
    return result, dict(sorted(unmapped.items())), missing


def evidence_records(records):
    if not any("evidence_level" in x for record in records for x in record["predictions"]):
        raise ValueError("No evidence assessment exists in these frozen records")
    return [
        dict(
            record,
            predictions=[
                x
                for x in record["predictions"]
                if x.get("evidence_level") in {"crop_supported", "cross_detector"}
            ],
        )
        for record in records
    ]


def fixed_score_metrics(evaluator, score=0.5):
    """Micro P/R at IoU=.50, score threshold, using official crowd ignore/matches."""
    import numpy as np

    params = evaluator.params
    iou_index = next(i for i, t in enumerate(params.iouThrs) if np.isclose(t, 0.5))
    result = {}
    for label, area in zip(params.areaRngLbl, params.areaRng):
        tp = fp = gt = ignored = 0
        for er in evaluator.evalImgs:
            if er is None or list(er["aRng"]) != list(area):
                continue
            eligible = np.asarray(er["dtScores"]) >= score
            excluded = np.asarray(er["dtIgnore"])[iou_index].astype(bool)
            matched = np.asarray(er["dtMatches"])[iou_index] > 0
            tp += int(np.sum(eligible & ~excluded & matched))
            fp += int(np.sum(eligible & ~excluded & ~matched))
            ignored += int(np.sum(eligible & excluded))
            gt += int(np.sum(~np.asarray(er["gtIgnore"]).astype(bool)))
        result[label] = {
            "tp": tp,
            "fp": fp,
            "fn": gt - tp,
            "gt": gt,
            "ignored_detections": ignored,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / gt if gt else None,
        }
    return {
        "iou": 0.5,
        "score_threshold": score,
        "max_detections": params.maxDets[-1],
        "by_area": result,
    }


def coco_error_examples(evaluator, score_threshold, limit=20):
    """Use official all-area IoU=.50 matches, not a second approximate matcher."""
    import numpy as np

    idx = next(i for i, t in enumerate(evaluator.params.iouThrs) if np.isclose(t, 0.5))
    area = evaluator.params.areaRng[0]
    fp = []
    fn = []
    for row in evaluator.evalImgs:
        if row is None or list(row["aRng"]) != list(area):
            continue
        category = evaluator.cocoGt.cats[row["category_id"]]["name"]
        gt_matches = row["gtMatches"][idx]
        scores = dict(zip(row["dtIds"], row["dtScores"]))
        for dt_id, score, match, ignored in zip(
            row["dtIds"], row["dtScores"], row["dtMatches"][idx], row["dtIgnore"][idx]
        ):
            if score >= score_threshold and not match and not ignored:
                fp.append(
                    {
                        "image_id": int(row["image_id"]),
                        "category": category,
                        "score": float(score),
                        "bbox_xywh": evaluator.cocoDt.anns[dt_id]["bbox"],
                    }
                )
        for gt_id, match, ignored in zip(row["gtIds"], gt_matches, row["gtIgnore"]):
            if not ignored and (not match or scores[match] < score_threshold):
                fn.append(
                    {
                        "image_id": int(row["image_id"]),
                        "category": category,
                        "bbox_xywh": evaluator.cocoGt.anns[gt_id]["bbox"],
                    }
                )
    return {
        "false_positives": sorted(fp, key=lambda x: -x["score"])[:limit],
        "false_negatives": fn[:limit],
        "limit": limit,
    }


def official_results(detections, iou_type):
    """Keep actual segmentations and force area computation from masks in segm mode."""
    if iou_type not in {"bbox", "segm"}:
        raise ValueError("Unsupported official IoU type")
    if iou_type == "bbox":
        return detections
    rows = []
    for p in detections:
        mask = p.get("segmentation")
        if not isinstance(mask, dict) or not mask.get("counts") or not mask.get("size"):
            raise ValueError("Mask evaluation cannot substitute bounding boxes for segmentation")
        row = dict(p)
        row.pop("bbox", None)
        rows.append(row)
    return rows


def coco_eval(annotations, detections, image_ids, score_threshold, iou_type="bbox"):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    detections = official_results(detections, iou_type)
    gt = COCO(str(annotations))
    if detections:
        dt = gt.loadRes(detections)
    else:
        dt = COCO()
        dt.dataset = {
            "images": gt.dataset["images"],
            "categories": gt.dataset["categories"],
            "annotations": [],
        }
        dt.createIndex()
    evaluator = COCOeval(gt, dt, iou_type)
    evaluator.params.imgIds = image_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = (
        "AP",
        "AP50",
        "AP75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "AR1",
        "AR10",
        "AR100",
        "AR_small",
        "AR_medium",
        "AR_large",
    )
    return {
        "metrics": {name: float(v) if v >= 0 else None for name, v in zip(names, evaluator.stats)},
        "fixed_score": fixed_score_metrics(evaluator, score_threshold),
        "error_examples": coco_error_examples(evaluator, score_threshold),
        "occlusion": "Not measured: COCO instance labels do not encode occlusion severity.",
    }


def lvis_eval(annotations, detections, image_ids, iou_type="bbox"):
    """Official LVIS evaluator retains federated positive/negative class metadata."""
    from lvis import LVIS, LVISEval, LVISResults

    detections = official_results(detections, iou_type)
    gt = LVIS(str(annotations))
    if not detections:
        raise ValueError("LVIS API requires at least one result; report no detections separately")
    evaluator = LVISEval(gt, LVISResults(gt, detections, max_dets=300), iou_type)
    evaluator.params.img_ids = image_ids
    try:
        evaluator.run()
    except AttributeError as exc:
        # PyPI lvis 0.5.3 predates NumPy 2 and references removed np.float.
        # Do not monkeypatch NumPy or silently change federated evaluation semantics.
        if "numpy" in str(exc) and "float" in str(exc):
            raise RuntimeError(
                "Installed LVIS evaluator is incompatible with NumPy 2. "
                "Use the pinned upstream revision documented in docs/QUALITY_PROTOCOL.md."
            ) from exc
        raise
    return {
        "metrics": {
            name: float(v) if v >= 0 else None for name, v in evaluator.get_results().items()
        },
        "fixed_score": "Not measured; official federated AP/AR is used, not COCO micro P/R.",
        "occlusion": "Not measured",
    }


def open_images_export(records, mapping, output):
    """Official challenge CSV format. No score calculated without official evaluator."""
    if not all(
        isinstance(v, str) and re.fullmatch(r"/[mg]/[A-Za-z0-9_]+", v) for v in mapping.values()
    ):
        raise ValueError("Open Images requires valid official MIDs")
    unmapped = Counter()
    count = 0
    with Path(output).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ImageID", "LabelName", "Score", "XMin", "XMax", "YMin", "YMax"])
        for record in records:
            for pred in record["predictions"]:
                if pred.get("kind") != "object" or not pred.get("box"):
                    continue
                if pred["category"] not in mapping:
                    unmapped[pred["category"]] += 1
                    continue
                x1, y1, x2, y2 = pred["box"]
                score = pred["score"]
                if (
                    not all(math.isfinite(x) and 0 <= x <= 1 for x in (score, x1, y1, x2, y2))
                    or x1 >= x2
                    or y1 >= y2
                ):
                    raise ValueError("Invalid prediction")
                writer.writerow(
                    [record["image_id"], mapping[pred["category"]], score, x1, x2, y1, y2]
                )
                count += 1
    return {
        "exported": count,
        "unmapped": dict(sorted(unmapped.items())),
        "metrics": "Not measured: run Open Images official challenge evaluation with verified image-level labels, hierarchy, and group-of annotation handling.",
    }


def infer(images, image_map, ids, models, threads, detector_only=False, source_policy="auto"):
    from PIL import Image

    from visual_core.config import Settings
    from visual_core.engine import Engine, Options

    engine = Engine(
        Settings(models=models, tokens={"eval": "x" * 32}, device="cpu", threads=threads)
    )
    results = []
    for id_ in ids:
        metadata = image_map[id_]
        # LVIS image metadata may omit file_name; use annotated COCO URL basename only.
        name = metadata.get("file_name") or metadata["coco_url"].rsplit("/", 1)[-1]
        if Path(name).name != name:
            raise ValueError("Image filename must not contain a path")
        path = images / name
        with Image.open(path) as src:
            image = src.convert("RGB")
        if image.size != (metadata["width"], metadata["height"]):
            raise ValueError(f"Image dimensions do not match annotations: {id_}")
        begin = time.perf_counter()
        if detector_only:
            predictions = engine._detect(image, 0.05)
        else:
            predictions, _, _ = engine.analyze_image(
                image,
                Options(
                    source_specialization=None
                    if source_policy == "auto"
                    else source_policy == "specialized"
                ),
            )
        elapsed = time.perf_counter() - begin
        results.append(
            {
                "image_id": id_,
                "image_sha256": sha256(path),
                "seconds": elapsed,
                "predictions": predictions,
            }
        )
        print(f"{len(results)}/{len(ids)}: {id_}, {elapsed:.2f} s", flush=True)
    return results


def runtime_provenance(models, threads):
    from visual_core import engine
    from visual_core.model_registry import MODELS

    manifests = {}
    for key, (repo, rev) in MODELS.items():
        path = models / repo.rsplit("/", 1)[-1] / "visual-manifest.json"
        if path.is_file():
            manifests[key] = {"repo": repo, "revision": rev, "manifest_sha256": sha256(path)}
    # ru_maxrss reports bytes on macOS and KiB on Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "engine_sha256": sha256(engine.__file__),
        "model_manifests": manifests,
        "cpu_threads": threads,
        "peak_rss_bytes": int(rss if sys.platform == "darwin" else rss * 1024),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("coco", "lvis", "open-images"), required=True)
    p.add_argument("--annotations", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--predictions", type=Path, help="Load frozen records from a previous run")
    p.add_argument(
        "--mapping",
        type=Path,
        help="Explicit Visual ID to official category ID/MID JSON (required for LVIS/Open Images)",
    )
    p.add_argument("--sample", type=int, default=8)
    p.add_argument("--seed", type=int, default=20270101)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--score-threshold", type=float, default=0.5)
    p.add_argument(
        "--iou-type",
        choices=("bbox", "segm"),
        default="bbox",
        help="segm requires frozen predictions containing actual original-image masks",
    )
    p.add_argument(
        "--source-policy",
        choices=("auto", "baseline", "specialized"),
        default="auto",
        help="Research-only paired source policy, not an end-user quality mode.",
    )
    p.add_argument(
        "--detector-only",
        action="store_true",
        help="Measure RT-DETR only, not the application pipeline",
    )
    p.add_argument(
        "--compare-evidence",
        action="store_true",
        help="Also evaluate the crop_supported/cross_detector subset with identical official settings",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--open-images-csv", type=Path)
    args = p.parse_args()
    if not 0 <= args.score_threshold <= 1:
        p.error("Invalid score threshold")
    if args.iou_type == "segm" and (
        not args.predictions or args.dataset == "open-images" or args.compare_evidence
    ):
        p.error(
            "Mask evaluation requires frozen COCO/LVIS predictions; no evidence or CSV shortcut"
        )
    mapping = json.loads(args.mapping.read_text()) if args.mapping else None
    if args.dataset == "open-images":
        if not (args.predictions and mapping and args.open_images_csv):
            p.error("Open Images requires frozen predictions, verified MID mapping and CSV output")
        records = json.loads(args.predictions.read_text())["records"]
        result = open_images_export(records, mapping, args.open_images_csv)
    else:
        if not args.annotations:
            p.error("Official annotations are required")
        data = json.loads(args.annotations.read_text())
        image_map = {x["id"]: x for x in data["images"]}
        ids = sample_ids(data["images"], args.sample, args.seed)
        if args.predictions:
            frozen = json.loads(args.predictions.read_text())
            records = frozen["records"]
            if mapping is None:
                mapping = frozen.get("mapping")
            if frozen.get("annotation_sha256") not in (None, sha256(args.annotations)):
                p.error("Frozen records have a different annotation SHA-256")
            if sorted(x["image_id"] for x in records) != ids:
                p.error("Frozen records do not match selected image IDs")
        elif not (args.images and args.models):
            p.error("Inference requires images and verified local models")
        mapping = (
            mapping
            if mapping is not None
            else (coco_mapping(data["categories"]) if args.dataset == "coco" else None)
        )
        if (
            mapping is None
            or len(set(mapping.values())) != len(mapping)
            or not set(mapping.values()) <= {x["id"] for x in data["categories"]}
        ):
            p.error(
                "LVIS requires an explicit one-to-one mapping to official category IDs; invalid mapping"
            )
        if not args.predictions:
            before = runtime_provenance(args.models, args.threads)
            records = infer(
                args.images,
                image_map,
                ids,
                args.models,
                args.threads,
                args.detector_only,
                args.source_policy,
            )
            after = runtime_provenance(args.models, args.threads)
            if any(before[key] != after[key] for key in ("engine_sha256", "model_manifests")):
                raise RuntimeError(
                    "Engine or model manifests changed during inference; discard run"
                )
        mask_missing = None
        if args.iou_type == "segm":
            detections, unmapped, mask_missing = mapped_mask_detections(records, image_map, mapping)
        else:
            detections, unmapped = mapped_detections(records, image_map, mapping)
        metrics = (
            coco_eval(args.annotations, detections, ids, args.score_threshold, args.iou_type)
            if args.dataset == "coco"
            else lvis_eval(args.annotations, detections, ids, args.iou_type)
        )
        result = {
            "dataset": args.dataset,
            "iou_type": args.iou_type,
            "mapped_predictions_missing_mask": mask_missing,
            "annotation_sha256": sha256(args.annotations),
            "subset": len(ids) != len(image_map),
            "sample": len(ids),
            "seed": args.seed,
            "image_ids": ids,
            "mode": "replay"
            if args.predictions
            else ("detector_only" if args.detector_only else "automatic"),
            "mapping": mapping,
            "source_policy": frozen.get("source_policy", "historical")
            if args.predictions
            else args.source_policy,
            "unmapped_prediction_counts": unmapped,
            "mapped_detection_count": len(detections),
            "records": records,
            "provenance": frozen.get("provenance")
            if args.predictions
            else runtime_provenance(args.models, args.threads),
            **metrics,
        }
    if args.compare_evidence:
        if args.dataset != "coco":
            p.error("Evidence comparison currently uses official COCO evaluation")
        supported = evidence_records(records)
        selected, excluded = mapped_detections(supported, image_map, mapping)
        result["supported_only"] = {
            "evidence_levels": ["crop_supported", "cross_detector"],
            "mapped_detection_count": len(selected),
            "unmapped_prediction_counts": excluded,
            **coco_eval(args.annotations, selected, ids, args.score_threshold),
        }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
