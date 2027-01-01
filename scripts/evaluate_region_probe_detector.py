"""Actual paired global RT-DETR detections with supervised region relabeling.

This experiment tests label corrections, not proposal recall or the full hybrid
pipeline. No production recognition results are modified. The candidate rule is
selected using only validation captures and frozen before test inference.
"""

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_official import coco_eval
from scripts.evaluate_quality import box_iou
from scripts.train_region_probe import SHARD_HASHES, combine, digest, pixel_box, write_json
from visual_core.model_registry import MODELS, verify
from visual_core.source_specialization import COCO_NAMES
from visual_core.taxonomy import object_id

ANNOTATION_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
RULES = [None] + [
    dict(zip(("weight", "score_ceiling", "margin"), values))
    for values in itertools.product((0.25, 0.5, 0.75), (0.55, 0.75), (0.5, 1.0))
]
CLASS_INDEX = {object_id(name): i for i, name in enumerate(COCO_NAMES)}


def relabel(rows, features, text, classes, coefficients, rule):
    if rule is None or not rows:
        return [dict(row) for row in rows]
    scores = combine(features, text, classes, coefficients, rule["weight"])
    candidate = [dict(row) for row in rows]
    trained = set(classes.tolist())
    for i, row in enumerate(rows):
        if row["category"] not in CLASS_INDEX or row["score"] > rule["score_ceiling"]:
            continue
        ranked = np.argsort(scores[i])
        winner, runner = ranked[-1], ranked[-2]
        proposed = object_id(COCO_NAMES[winner])
        if (
            winner not in trained
            or proposed == row["category"]
            or scores[i, winner] - scores[i, runner] < rule["margin"]
            or any(
                k != i
                and other["category"] == proposed
                and box_iou(row["box"], other["box"]) >= 0.5
                for k, other in enumerate(candidate)
            )
        ):
            continue
        candidate[i]["category"] = proposed
        candidate[i]["original_category"] = row["category"]
        candidate[i]["score_type"] = "original_detector_rank_not_new_label_probability"
    return candidate


def extract(path, groups, engine):
    import pyarrow.parquet as pq

    start = time.perf_counter()
    table = pq.read_table(path)
    outputs = []
    for index, group in enumerate(groups, 1):
        row = table.slice(group["row"], 1).to_pylist()[0]
        if (
            row["image_id"] != group["image_id"]
            or hashlib.sha256(row["image"]["bytes"]).hexdigest() != group["sha256"]
        ):
            raise ValueError("Frozen image mismatch")
        with Image.open(io.BytesIO(row["image"]["bytes"])) as original:
            with original.convert("RGB") as image:
                # The production primary detector's usual .45 threshold; .50
                # is the predeclared operational matching threshold.
                predictions = engine._detect(image, 0.45)
                features = []
                for off in range(0, len(predictions), 16):
                    crops = []
                    try:
                        for p in predictions[off : off + 16]:
                            x1, y1, x2, y2 = p["box"]
                            crop = image.crop(
                                pixel_box(
                                    [
                                        x1 * image.width,
                                        y1 * image.height,
                                        x2 * image.width,
                                        y2 * image.height,
                                    ],
                                    *image.size,
                                )
                            )
                            crops.append(crop)
                        features.append(engine._images(crops).cpu().numpy())
                    finally:
                        for crop in crops:
                            crop.close()
                outputs.append(
                    (
                        row["image_id"],
                        image.size,
                        predictions,
                        np.concatenate(features) if features else np.empty((0, 0)),
                    )
                )
        if index % 10 == 0:
            print(f"{index}/{len(groups)} images, {time.perf_counter() - start:.1f}s", flush=True)
    return outputs


def measure(outputs, text, classes, coefficients, rule, annotations, mapping):
    detections = []
    by_image = []
    changes = 0
    for image_id, (w, h), rows, features in outputs:
        results = relabel(rows, features, text, classes, coefficients, rule)
        changes += sum("original_category" in r for r in results)
        by_image.append({"image_id": image_id, "width": w, "height": h, "predictions": results})
        for row in results:
            if row["category"] not in mapping:
                continue
            x1, y1, x2, y2 = row["box"]
            detections.append(
                {
                    "image_id": image_id,
                    "category_id": mapping[row["category"]],
                    "score": row["score"],
                    "bbox": [x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h],
                }
            )
    with contextlib.redirect_stdout(io.StringIO()):
        result = coco_eval(annotations, detections, [r[0] for r in outputs], 0.5)
    result["changes"] = changes
    total = result["fixed_score"]["by_area"]["all"]
    total["f1"] = 2 * total["tp"] / (2 * total["tp"] + total["fp"] + total["fn"])
    return result, by_image


def choose_rule(baseline, attempts):
    base = baseline["fixed_score"]["by_area"]["all"]
    small = baseline["fixed_score"]["by_area"]["small"]["recall"]
    eligible = [
        (rule, result)
        for rule, result in attempts
        if result["fixed_score"]["by_area"]["all"]["precision"] >= base["precision"]
        and result["fixed_score"]["by_area"]["all"]["recall"] >= base["recall"]
        and result["fixed_score"]["by_area"]["small"]["recall"] >= small
        and result["fixed_score"]["by_area"]["all"]["tp"] >= base["tp"] + 2
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda pair: (pair[1]["fixed_score"]["by_area"]["all"]["f1"], -pair[1]["changes"]),
    )[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if digest(args.val) != SHARD_HASHES["val"] or digest(args.annotations) != ANNOTATION_SHA:
        raise ValueError("Unverified dataset revision")
    model_paths = {k: verify(args.models, k) for k in ("detector", "semantic")}
    selection = json.loads((args.pilot / "selection.json").read_text())
    frozen = json.loads((args.pilot / "frozen-head.json").read_text())
    if (
        digest(args.pilot / "selection.json") != frozen["manifest_sha256"]
        or digest(args.pilot / "head.npz") != frozen["head_sha256"]
    ):
        raise ValueError("Frozen head or selection changed")
    with np.load(args.pilot / "head.npz", allow_pickle=False) as head:
        classes, coefficients, text = [
            head[k] for k in ("classes", "coefficients", "text_features")
        ]
    annotation_data = json.loads(args.annotations.read_text())
    mapping = {object_id(c["name"]): c["id"] for c in annotation_data["categories"]}
    if list(sorted(mapping)) != list(sorted(CLASS_INDEX)):
        raise ValueError("Official mapping mismatch")
    from visual_core.config import Settings
    from visual_core.engine import Engine

    engine = Engine(
        Settings(models=args.models, tokens={"pilot": "x" * 32}, threads=args.threads, device="cpu")
    )
    validation = selection["splits"]["validation"][:30]
    test = selection["splits"]["test"][:60]
    report = {
        "scope": "Global RT-DETR only; same boxes, scores, and inputs; learned label "
        "re-ranking. Not the whole Visual hybrid pipeline or a general accuracy claim.",
        "selection_sha256": frozen["manifest_sha256"],
        "head_sha256": frozen["head_sha256"],
        "annotation_sha256": ANNOTATION_SHA,
        "models": {
            k: {"reference": MODELS[k], "manifest_sha256": digest(p / "visual-manifest.json")}
            for k, p in model_paths.items()
        },
        "software_sha256": digest(__file__),
        "validation_ids": [x["image_id"] for x in validation],
        "test_ids": [x["image_id"] for x in test],
    }
    print("Validation inference", flush=True)
    start = time.perf_counter()
    v = extract(args.val, validation, engine)
    report["validation_seconds"] = time.perf_counter() - start
    baseline, _ = measure(v, text, classes, coefficients, None, args.annotations, mapping)
    attempts = [
        (r, measure(v, text, classes, coefficients, r, args.annotations, mapping)[0])
        for r in RULES[1:]
    ]
    rule = choose_rule(baseline, attempts)
    report["validation"] = {
        "baseline": baseline,
        "candidates": [{"rule": r, "result": m} for r, m in attempts],
        "selected": rule,
    }
    write_json(args.out / "frozen-detector-rule.json", report)
    print("Frozen validation rule", rule, flush=True)
    # Even if the gate selects no relabeling, run the predeclared strongest
    # nontrivial validation candidate as a separately labeled diagnostic.
    experimental = (
        rule
        or max(
            attempts,
            key=lambda pair: (pair[1]["fixed_score"]["by_area"]["all"]["f1"], -pair[1]["changes"]),
        )[0]
    )
    print("Test inference (diagnostic rule)", experimental, flush=True)
    start = time.perf_counter()
    t = extract(args.val, test, engine)
    report["test_seconds"] = time.perf_counter() - start
    bm, br = measure(t, text, classes, coefficients, None, args.annotations, mapping)
    cm, cr = measure(t, text, classes, coefficients, experimental, args.annotations, mapping)
    report["test"] = {
        "baseline": bm,
        "candidate_rule": experimental,
        "candidate": cm,
        "gate_passed": rule is not None and choose_rule(bm, [(rule, cm)]) is not None,
        "baseline_rows": br,
        "candidate_rows": cr,
    }
    write_json(args.out / "detector-report.json", report)
    print(
        "Test baseline",
        bm["fixed_score"]["by_area"]["all"],
        "candidate",
        cm["fixed_score"]["by_area"]["all"],
        "gate",
        report["test"]["gate_passed"],
        flush=True,
    )


if __name__ == "__main__":
    main()
