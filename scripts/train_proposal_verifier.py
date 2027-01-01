"""Learn RT-DETR proposal verification from actual positives and hard negatives.

Research only: no production weights/defaults are changed. Exact public input hashes,
image-group exclusions and a frozen validation rule are required before evaluation.
"""

import argparse
import contextlib
import hashlib
import io
import json
import random
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate_official import coco_eval, coco_mapping, mapped_detections
from scripts.evaluate_quality import box_iou
from scripts.evaluate_region_probe_detector import ANNOTATION_SHA, CLASS_INDEX
from scripts.train_region_probe import (
    SHARD_HASHES,
    digest,
    fingerprint,
    known_ids,
    pixel_box,
    write_json,
)
from visual_core.model_registry import MODELS, verify
from visual_core.source_specialization import COCO_NAMES

SEED = 20270103
PROPOSAL_FLOOR = 0.30
BASE_THRESHOLD = 0.50
SIZES = {"train": 140, "validation": 50, "test": 90}


def prior_references(docs):
    """Retain both explicitly frozen hashes and known historic COCO IDs."""
    ids = known_ids(docs.parent)
    hashes, fingerprints = set(), set()
    references = (
        "region-probe-coco-selection.json",
        "region-probe-lvis-selection-reference.json",
        "source-specialization-independent-coco-selection.json",
    )
    for name in references:
        data = json.loads((docs / name).read_text())
        for key in (
            "known_excluded_ids",
            "prior_excluded_image_ids",
            "excluded_image_ids",
            "image_ids",
        ):
            ids.update(data.get(key, ()))
        groups = [r for s in data.get("splits", {}).values() for r in s] + data.get("images", [])
        for row in groups:
            ids.add(row["image_id"])
            hashes.add(row["sha256"])
            if "dhash" in row:
                fingerprints.add(int(row["dhash"], 16))
    return ids, hashes, fingerprints, {name: digest(docs / name) for name in references}


def select_images(table, annotation_data, docs, sizes):
    excluded, hashes, fingerprints, references = prior_references(docs)
    valid = {row["id"]: row for row in annotation_data["images"]}
    image_ids = table["image_id"].to_pylist()
    # Screen previous evaluation captures even when their old manifest only has IDs.
    for i, image_id in enumerate(image_ids):
        if image_id in excluded:
            raw = table.slice(i, 1).to_pylist()[0]["image"]["bytes"]
            hashes.add(hashlib.sha256(raw).hexdigest())
            with Image.open(io.BytesIO(raw)) as im:
                fingerprints.add(fingerprint(im))
    order = [
        i for i, image_id in enumerate(image_ids) if image_id in valid and image_id not in excluded
    ]
    random.Random(SEED).shuffle(order)
    prior_ids = sorted(excluded)
    splits = {}
    cursor = 0
    for split, n in sizes.items():
        groups = []
        while len(groups) < n and cursor < len(order):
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
                    raise ValueError("Image and official annotation dimensions differ")
                phash = fingerprint(im)
            if any((phash ^ previous).bit_count() <= 4 for previous in fingerprints):
                continue
            excluded.add(image_id)
            hashes.add(sha)
            fingerprints.add(phash)
            groups.append({"row": i, "image_id": image_id, "sha256": sha, "dhash": f"{phash:016x}"})
        if len(groups) != n:
            raise ValueError(f"Insufficient independent {split} images")
        splits[split] = groups
    return {
        "schema": "visual-proposal-verifier-v1",
        "seed": SEED,
        "references": references,
        "excluded_image_ids": prior_ids,
        "shard_sha256": SHARD_HASHES["val"],
        "annotation_sha256": ANNOTATION_SHA,
        "splits": splits,
    }


def logit(score):
    score = np.clip(score, 1e-5, 1 - 1e-5)
    return np.log(score / (1 - score))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def proposal_features(rows, embeddings, text):
    """Features available at inference; no ground-truth, image id or filenames."""
    if not rows:
        return np.empty((0, 94)), np.empty((0, 94 + text.shape[1]))
    similarities = embeddings @ text.T
    std = np.maximum(similarities.std(axis=1), 1e-8)
    scores = (similarities - similarities.mean(axis=1, keepdims=True)) / std[:, None]
    out = []
    for i, row in enumerate(rows):
        label = CLASS_INDEX[row["category"]]
        scores_i = scores[i]
        rivals = np.delete(scores_i, label)
        x1, y1, x2, y2 = row["box"]
        w, h = x2 - x1, y2 - y1
        overlaps = [
            (box_iou(row["box"], other["box"]), other["category"] == row["category"])
            for j, other in enumerate(rows)
            if j != i
            and (other["score"] > row["score"] or other["score"] == row["score"] and j < i)
        ]
        same = max((iou for iou, eq in overlaps if eq), default=0.0)
        different = max((iou for iou, eq in overlaps if not eq), default=0.0)
        onehot = np.zeros(len(COCO_NAMES))
        onehot[label] = 1
        # 14 compact signed evidence / geometry features and 80 category indicators.
        features = [
            logit(row["score"]),
            scores_i[label],
            scores_i[label] - rivals.max(),
            (scores_i > scores_i[label]).mean(),
            similarities[i, label],
            np.log(max(w * h, 1e-8)),
            np.log(max(w, 1e-8) / max(h, 1e-8)),
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            min(x1, y1, 1 - x2, 1 - y2),
            same,
            different,
            np.log1p(len(rows)),
            np.log1p(sum(eq and iou >= 0.5 for iou, eq in overlaps)),
        ]
        out.append(np.r_[features, onehot])
    compact = np.asarray(out)
    return compact, np.column_stack((compact, embeddings))


def fit(x, y, embedding=False):
    """L2-regularized logistic ranking head; deterministic full-batch gradient."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if set(y) != {0, 1}:
        raise ValueError("Verifier requires both true proposals and genuine negatives")
    mu = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    # Do not amplify category indicators or tiny embedding variance. Bound block
    # norms to avoid overfitting hundreds of semantic dimensions on few images.
    scale[14:94] = 1.0
    if embedding:
        scale[94:] = max(float(np.median(scale[94:])), 0.005) * 8
    z = np.column_stack(((x - mu) / scale, np.ones(len(x))))
    coef = np.zeros(z.shape[1])
    coef[-1] = logit(y.mean())
    reg = 0.01
    spectral = np.linalg.norm(z, ord="fro") ** 2 / len(z)
    # Conservative Lipschitz upper bound. Backtracking is not needed.
    lr = 1 / (0.25 * spectral + reg)
    for _ in range(1200):
        penalty = reg * coef
        penalty[-1] = 0
        grad = z.T @ (sigmoid(z @ coef) - y) / len(y) + penalty
        coef -= lr * grad
        if np.max(np.abs(grad)) < 1e-6:
            break
    return {"mu": mu, "scale": scale, "coef": coef}


def predict(x, model):
    z = (x - model["mu"]) / model["scale"]
    return z @ model["coef"][:-1] + model["coef"][-1]


def records(outputs, head=None, weight=0.0, feature_set=0):
    result = []
    for item in outputs:
        rows = [dict(row) for row in item["predictions"]]
        if head is not None and weight > 0 and rows:
            learned = predict(item["features"][feature_set], head)
            base = logit(np.array([row["score"] for row in rows]))
            for row, rank in zip(
                rows, sigmoid((1 - weight) * base + weight * learned), strict=True
            ):
                row["original_detector_score"] = row["score"]
                row["score"] = float(rank)
                row["score_type"] = "experimental_learned_rank_not_calibrated_probability"
        result.append(
            {
                "image_id": item["image_id"],
                "width": item["width"],
                "height": item["height"],
                "predictions": rows,
            }
        )
    return result


def extract(table, groups, engine, text):
    outputs = []
    start = time.perf_counter()
    for i, group in enumerate(groups, 1):
        row = table.slice(group["row"], 1).to_pylist()[0]
        raw = row["image"]["bytes"]
        if (
            row["image_id"] != group["image_id"]
            or hashlib.sha256(raw).hexdigest() != group["sha256"]
        ):
            raise ValueError("Frozen capture changed")
        with Image.open(io.BytesIO(raw)) as original, original.convert("RGB") as image:
            rows = engine._detect(image, PROPOSAL_FLOOR)
            embeddings = []
            for offset in range(0, len(rows), 16):
                crops = []
                try:
                    for p in rows[offset : offset + 16]:
                        x1, y1, x2, y2 = p["box"]
                        crops.append(
                            image.crop(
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
                        )
                    embeddings.append(engine._images(crops).cpu().numpy())
                finally:
                    for crop in crops:
                        crop.close()
            features = proposal_features(
                rows,
                np.concatenate(embeddings) if embeddings else np.empty((0, text.shape[1])),
                text,
            )
            outputs.append(
                {
                    "image_id": group["image_id"],
                    "width": image.width,
                    "height": image.height,
                    "predictions": rows,
                    "features": features,
                }
            )
        if i % 10 == 0:
            print(
                f"{i}/{len(groups)} images, {sum(len(x['predictions']) for x in outputs)} proposals, {time.perf_counter() - start:.1f}s",
                flush=True,
            )
    return outputs


def official_training_targets(outputs, annotation_path, mapping):
    """Exactly the official COCO all-area crowd/duplicate matching at IoU .50."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    recs = records(outputs)
    detections, unmapped = mapped_detections(recs, {r["image_id"]: r for r in recs}, mapping)
    if unmapped:
        raise ValueError(f"Unmapped detector categories: {unmapped}")
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotation_path))
        dt = gt.loadRes(detections)
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = [r["image_id"] for r in recs]
        evaluator.evaluate()
    labels = np.full(len(detections), -1, dtype=int)
    iou_index = next(i for i, t in enumerate(evaluator.params.iouThrs) if np.isclose(t, 0.5))
    for er in evaluator.evalImgs:
        if er is None or list(er["aRng"]) != list(evaluator.params.areaRng[0]):
            continue
        for i, dt_id in enumerate(er["dtIds"]):
            if not er["dtIgnore"][iou_index][i]:
                labels[dt_id - 1] = int(er["dtMatches"][iou_index][i] > 0)
    types = Counter()
    for i, label in enumerate(labels):
        if label == 1:
            types["true_positive"] += 1
        elif label < 0:
            types["officially_ignored_or_capped"] += 1
        else:
            det = detections[i]
            x, y, w, h = det["bbox"]
            overlaps = []
            for ann in gt.imgToAnns[det["image_id"]]:
                if ann.get("iscrowd"):
                    continue
                a, b, c, d = ann["bbox"]
                overlaps.append(
                    (
                        box_iou([x, y, x + w, y + h], [a, b, a + c, b + d]),
                        ann["category_id"] == det["category_id"],
                    )
                )
            if any(iou >= 0.5 and same for iou, same in overlaps):
                types["same_class_duplicate"] += 1
            elif any(iou >= 0.5 for iou, same in overlaps):
                types["wrong_class_overlap"] += 1
            elif any(iou >= 0.1 for iou, same in overlaps):
                types["localization_or_partial_overlap"] += 1
            else:
                types["background_or_unannotated"] += 1
    return labels, dict(types)


def measure(outputs, annotations, mapping, threshold, head=None, weight=0.0, feature_set=0):
    recs = records(outputs, head, weight, feature_set)
    detections, unmapped = mapped_detections(recs, {r["image_id"]: r for r in recs}, mapping)
    if unmapped:
        raise ValueError("Unexpected unmapped category")
    with contextlib.redirect_stdout(io.StringIO()):
        result = coco_eval(annotations, detections, [r["image_id"] for r in recs], threshold)
    total = result["fixed_score"]["by_area"]["all"]
    total["f1"] = 2 * total["tp"] / max(1, 2 * total["tp"] + total["fp"] + total["fn"])
    total["fdr"] = total["fp"] / max(1, total["tp"] + total["fp"])
    return result, recs


def passes(base, candidate):
    b, c = (r["fixed_score"]["by_area"] for r in (base, candidate))
    if c["all"]["precision"] is None or c["small"]["recall"] is None:
        return False
    return (
        c["all"]["tp"] >= b["all"]["tp"] + 2
        and c["all"]["precision"] >= b["all"]["precision"]
        and c["all"]["recall"] >= b["all"]["recall"]
        and c["small"]["recall"] >= b["small"]["recall"]
        and candidate["metrics"]["AP"] >= base["metrics"]["AP"]
    )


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
    models = {k: verify(args.models, k) for k in ("detector", "semantic")}
    import pyarrow.parquet as pq
    import torch
    import transformers

    from visual_core.config import Settings
    from visual_core.engine import Engine

    annotation_data = json.loads(args.annotations.read_text())
    mapping = coco_mapping(annotation_data["categories"])
    table = pq.read_table(args.val)
    selection = select_images(
        table, annotation_data, Path(__file__).resolve().parents[1] / "docs" / "benchmarks", SIZES
    )
    manifest_path = args.out / "selection.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != selection:
        raise ValueError("Previously frozen image selection changed")
    write_json(manifest_path, selection)
    print("Frozen selection", digest(manifest_path), flush=True)
    engine = Engine(
        Settings(models=args.models, tokens={"pilot": "x" * 32}, threads=args.threads, device="cpu")
    )
    text = engine._text_features(["a photo of a " + name for name in COCO_NAMES]).cpu().numpy()
    durations = {}
    start = time.perf_counter()
    train = extract(table, selection["splits"]["train"], engine, text)
    durations["train"] = time.perf_counter() - start
    labels, types = official_training_targets(train, args.annotations, mapping)
    print("Training targets:", types, flush=True)
    models_fit = [
        fit(
            np.concatenate([r["features"][k] for r in train])[labels >= 0],
            labels[labels >= 0],
            embedding=k == 1,
        )
        for k in (0, 1)
    ]
    del train
    start = time.perf_counter()
    validation = extract(table, selection["splits"]["validation"], engine, text)
    durations["validation"] = time.perf_counter() - start
    baseline, _ = measure(validation, args.annotations, mapping, BASE_THRESHOLD)
    candidates = []
    for k in (0, 1):
        for weight in (0.25, 0.5, 1.0):
            for threshold in (0.4, 0.5, 0.6):
                result, _ = measure(
                    validation, args.annotations, mapping, threshold, models_fit[k], weight, k
                )
                row = {
                    "features": k,
                    "weight": weight,
                    "threshold": threshold,
                    "metrics": result,
                    "passes": passes(baseline, result),
                }
                candidates.append(row)
                print(
                    "Validation candidate",
                    k,
                    weight,
                    threshold,
                    result["fixed_score"]["by_area"]["all"],
                    row["passes"],
                    flush=True,
                )
    selected = max(
        candidates,
        key=lambda row: (
            row["passes"],
            row["metrics"]["fixed_score"]["by_area"]["all"]["f1"],
            row["metrics"]["metrics"]["AP"],
            -row["weight"],
        ),
    )
    frozen = {
        "validation_gate_passed": selected["passes"],
        "rule": {k: selected[k] for k in ("features", "weight", "threshold")},
        "selection_sha256": digest(manifest_path),
    }
    head = models_fit[selected["features"]]
    np.savez_compressed(args.out / "frozen-head.npz", **head, text=text)
    frozen["head_sha256"] = digest(args.out / "frozen-head.npz")
    write_json(args.out / "frozen-rule.json", frozen)
    write_json(
        args.out / "validation-report.json",
        {"baseline": baseline, "candidates": candidates, "frozen": frozen, "train_targets": types},
    )
    print("Frozen validation rule", frozen, flush=True)
    del validation
    # No held-out inference, labels, or outcomes have been used for fitting or selection.
    start = time.perf_counter()
    test = extract(table, selection["splits"]["test"], engine, text)
    durations["test"] = time.perf_counter() - start
    b, br = measure(test, args.annotations, mapping, BASE_THRESHOLD)
    c, cr = measure(
        test,
        args.annotations,
        mapping,
        selected["threshold"],
        head,
        selected["weight"],
        selected["features"],
    )
    report = {
        "scope": "Global RT-DETR proposal reranking only; not full hybrid recognition or calibration.",
        "images": SIZES,
        "proposal_floor": PROPOSAL_FLOOR,
        "baseline_threshold": BASE_THRESHOLD,
        "models": {
            k: {"reference": MODELS[k], "manifest_sha256": digest(p / "visual-manifest.json")}
            for k, p in models.items()
        },
        "software_sha256": digest(__file__),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "threads": args.threads,
        "device": "cpu",
        "split_inference_seconds": durations,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "train_targets": types,
        "frozen": frozen,
        "validation": {"baseline": baseline, "selected": selected},
        "test": {"baseline": b, "candidate": c, "gate_passed": selected["passes"] and passes(b, c)},
    }
    write_json(args.out / "report.json", report)
    write_json(args.out / "test-rows.json", {"baseline": br, "candidate": cr})
    print(json.dumps(report["test"], indent=2), flush=True)


if __name__ == "__main__":
    main()
