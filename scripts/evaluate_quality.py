"""Strict, offline object quality evaluation for a frozen, explicitly scoped dataset.

No model inference, threshold fitting, aliases inferred from predictions or implicit
negative labels. Official benchmark scores remain in evaluate_official.py.
"""

import argparse
import bisect
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "visual-quality-v1"
IOU_THRESHOLDS = tuple(i / 100 for i in range(50, 100, 5))
SPLITS = {"train", "development", "calibration", "validation", "test"}
OCCLUSION = {"none", "partial", "heavy", "unknown"}
SHA = re.compile(r"[a-f0-9]{64}")


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def is_hash(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def number(value, lower=0, upper=math.inf):
    return type(value) in (float, int) and math.isfinite(value) and lower <= value <= upper


def text(value):
    return isinstance(value, str) and bool(value.strip())


def box_ok(box):
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(number(x, 0, 1) for x in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def box_iou(a, b):
    inter = intersection(a, b)
    return inter / (area(a) + area(b) - inter)


def validate_mask(mask, shape):
    need(isinstance(mask, dict), "Mask must be row-major binary RLE")
    w, h = mask.get("width"), mask.get("height")
    counts = mask.get("counts")
    need(
        type(w) is int
        and type(h) is int
        and 0 < w * h <= 1048576
        and w > 0
        and h > 0
        and [w, h] == shape,
        "Mask dimensions must match the declared common full-image raster",
    )
    need(
        isinstance(counts, list)
        and 1 <= len(counts) <= 100000
        and all(type(n) is int and n >= 0 for n in counts)
        and sum(counts) == w * h
        and all(n > 0 for n in counts[1:]),
        "Invalid RLE counts",
    )
    need(sum(counts[1::2]) > 0, "Empty foreground mask")


def mask_iou(a, b):
    """Intersection/union over verified row-major binary RLE, without expanding pixels."""
    aa, bb = a["counts"], b["counts"]
    i = j = 0
    ra, rb = aa[0], bb[0]
    inter = union = 0
    while i < len(aa) and j < len(bb):
        length = min(ra, rb)
        ia, jb = i % 2, j % 2
        inter += length if ia and jb else 0
        union += length if ia or jb else 0
        ra -= length
        rb -= length
        if not ra:
            i += 1
            if i < len(aa):
                ra = aa[i]
        if not rb:
            j += 1
            if j < len(bb):
                rb = bb[j]
    return inter / union if union else 0.0


def validate_manifest(manifest, history=()):
    """Validate metadata and exact/group leakage; near-duplicate review is still required."""
    need(manifest.get("schema") == VERSION, "Unsupported manifest schema")
    for field in ("dataset", "annotation_protocol", "taxonomy_version"):
        need(text(manifest.get(field)), f"Manifest requires {field}")
    taxonomy = manifest.get("taxonomy")
    need(isinstance(taxonomy, dict) and taxonomy, "Explicit alias-to-canonical taxonomy required")
    need(
        all(
            text(k) and text(v) and not k.startswith("__unmapped__:") and taxonomy.get(v) == v
            for k, v in taxonomy.items()
        ),
        "Taxonomy must contain identity entries for every canonical class; no recursive aliases",
    )
    need(
        manifest.get("scope") in {"exhaustive", "selected"}, "Specify exhaustive or selected scope"
    )
    need(
        manifest.get("unmapped_policy") in {"unscored", "false_positive"},
        "Specify handling of unmapped predictions",
    )
    need(
        manifest["scope"] != "selected" or manifest["unmapped_policy"] == "unscored",
        "Selected targets cannot establish false positives",
    )
    protocol = manifest.get("operating_point")
    need(
        isinstance(protocol, dict) and number(protocol.get("score_threshold"), 0, 1),
        "Freeze an operating-point score threshold",
    )
    statuses = protocol.get("statuses")
    need(
        statuses is None
        or (
            isinstance(statuses, list)
            and statuses
            and all(text(x) for x in statuses)
            and len(set(statuses)) == len(statuses)
        ),
        "Statuses must be null (all) or a unique nonempty list",
    )
    need(
        protocol.get("score_type") == "raw_rank_score",
        "Ranking scores are raw, never presumed calibrated probabilities",
    )
    images = manifest.get("images")
    need(isinstance(images, list) and images, "Manifest requires images")
    ids, hashes, groups = set(), set(), {}
    # External history is a list of explicitly frozen prior image manifests.
    used_hashes, used_groups = set(), set()
    for old in history:
        need(
            isinstance(old, dict) and isinstance(old.get("images"), list) and old["images"],
            "History requires a nonempty image list",
        )
        for image in old["images"]:
            need(
                is_hash(image.get("sha256")) and text(image.get("group_id")),
                "History requires exact SHA-256 and near-duplicate group identities",
            )
            used_hashes.add(image["sha256"])
            used_groups.add(image["group_id"])
    for image in images:
        need(isinstance(image, dict), "Invalid image")
        for field in ("image_id", "group_id", "source", "license", "author"):
            need(text(image.get(field)), f"Image requires {field}")
        key, sha, group, split = (
            image["image_id"],
            image.get("sha256"),
            image["group_id"],
            image.get("split"),
        )
        need(key not in ids, "Duplicate image ID")
        need(is_hash(sha) and sha not in hashes, "Missing or duplicate image bytes")
        need(split in SPLITS, "Unknown split")
        need(group not in groups or groups[group] == split, "Group leaks across splits")
        if split == "test":
            need(
                sha not in used_hashes and group not in used_groups,
                "Test leakage: image bytes or group found in prior history",
            )
        ids.add(key)
        hashes.add(sha)
        groups[group] = split
        need(
            all(type(image.get(k)) is int and image[k] > 0 for k in ("width", "height")),
            "Missing image dimensions",
        )
        targets = image.get("annotations")
        need(isinstance(targets, list), "Explicit annotations (including empty images) required")
        seen = set()
        for row in targets:
            need(text(row.get("id")) and row["id"] not in seen, "Duplicate or missing target ID")
            seen.add(row["id"])
            need(
                text(row.get("category")) and taxonomy.get(row["category"]) == row["category"],
                "Annotation category must be canonical",
            )
            need(box_ok(row.get("box")), "Invalid normalized target box")
            need(row.get("occlusion", "unknown") in OCCLUSION, "Unknown occlusion label")
            need(type(row.get("ignore", False)) is bool, "Ignore flag must be Boolean")
            if "mask" in row:
                validate_mask(row["mask"], image.get("mask_size"))
    return {image["image_id"]: image for image in images}


def validate_run(run, manifest, images, split, manifest_hash):
    need(
        run.get("schema") == VERSION and run.get("complete") is True,
        "Only complete versioned prediction runs can be evaluated",
    )
    need(run.get("manifest_sha256") == manifest_hash, "Manifest bytes mismatch")
    need(run.get("split") == split, "Prediction split mismatch")
    for field in ("engine_sha256", "pipeline_sha256"):
        need(is_hash(run.get(field)), f"Missing immutable {field}")
    need(text(run.get("run_id")), "Run ID required")
    models = run.get("model_manifests")
    need(
        isinstance(models, dict)
        and models
        and all(text(k) and is_hash(v) for k, v in models.items()),
        "Model manifest hashes required",
    )
    records = run.get("records")
    need(isinstance(records, list), "Prediction records required")
    ids = list(images)
    seen = set()
    for r in records:
        key = r.get("image_id")
        need(key in images and key not in seen, "Unknown or duplicate prediction image ID")
        seen.add(key)
        image = images[key]
        need(r.get("image_sha256") == image["sha256"], "Prediction image bytes mismatch")
        need(isinstance(r.get("predictions"), list), "Missing prediction list")
        for p in r["predictions"]:
            # Unlocalized scene/attribute predictions and alternative diagnostic rows
            # belong outside the localized-object output.
            need(isinstance(p, dict), "Prediction must be an object")
            need(text(p.get("category")), "Prediction category required")
            need(box_ok(p.get("box")), "Invalid normalized prediction box")
            need(number(p.get("score"), 0, 1), "Invalid raw rank score")
            need(text(p.get("status", "unspecified")), "Invalid prediction status")
            if p.get("probability") is not None:
                need(number(p["probability"], 0, 1), "Invalid calibrated probability")
            if "mask" in p:
                validate_mask(p["mask"], image.get("mask_size"))
        for k in ("seconds", "rss_bytes", "vram_bytes"):
            need(r.get(k) is None or number(r[k]), f"Invalid measured {k}")
    need(seen == set(ids), "Incomplete prediction image coverage")
    return {r["image_id"]: r for r in records}


def classify_predictions(rows, taxonomy, policy):
    out, unmapped = [], Counter()
    for i, p in enumerate(rows):
        category = taxonomy.get(p["category"])
        if category is None:
            unmapped[p["category"]] += 1
            if policy == "unscored":
                continue
            category = "__unmapped__:" + p["category"]
        out.append(dict(p, canonical=category, index=i))
    return out, unmapped


def ordered(preds):
    return sorted(preds, key=lambda p: (-p["score"], p["index"]))


def matches(targets, preds, threshold, mode="box", ignore_unmatched=None):
    """Confidence-ordered one-to-one, class-aware matches, explicit ignore-only regions."""
    sim = (
        (lambda a, b: mask_iou(a["mask"], b["mask"]))
        if mode == "mask"
        else (lambda a, b: box_iou(a["box"], b["box"]))
    )
    available = {i for i, t in enumerate(targets) if not t.get("ignore")}
    labels = []
    for p in ordered(preds):
        overlaps = [
            (sim(p, t), i) for i, t in enumerate(targets) if t["category"] == p["canonical"]
        ]
        possible = [(v, i) for v, i in overlaps if i in available and v >= threshold]
        if possible:
            value, i = max(possible, key=lambda q: (q[0], -q[1]))
            available.remove(i)
            labels.append((p, "tp", i, value))
        elif any(v >= threshold and targets[i].get("ignore") for v, i in overlaps):
            labels.append((p, "ignored", None, None))
        elif ignore_unmatched is not None and ignore_unmatched(p):
            labels.append((p, "ignored", None, None))
        elif any(v >= threshold for v, i in overlaps):
            labels.append((p, "duplicate", None, None))
        else:
            wrong = any(
                sim(p, t) >= threshold and not t.get("ignore")
                for t in targets
                if t["category"] != p["canonical"]
            )
            reason = (
                "wrong_label"
                if wrong
                else (
                    "localization"
                    if any(v > 0 for v, i in overlaps if not targets[i].get("ignore"))
                    else "background_or_unannotated"
                )
            )
            labels.append((p, reason, None, None))
    return labels, available


def ratio(a, b):
    return a / b if b else None


def counts(tp, fp, fn, duplicate=0):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_discovery_rate": ratio(fp, tp + fp),
        "duplicates": duplicate,
        "duplicate_rate": ratio(duplicate, tp + fp),
    }


def mean(values):
    actual = [v for v in values if v is not None]
    return statistics.fmean(actual) if actual else None


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * p
    lo = int(index)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (index - lo)


def timing_summary(records):
    result = {}
    for key in ("seconds", "rss_bytes", "vram_bytes"):
        observed = [r[key] for r in records.values() if r.get(key) is not None]
        result[key] = {
            "measured_images": len(observed),
            "total_images": len(records),
            "median": percentile(observed, 0.5),
            "p95": percentile(observed, 0.95),
            "max": max(observed) if observed else None,
        }
    return result


def group_names(t, image):
    pixels = area(t["box"]) * image["width"] * image["height"]
    groups = [
        "all",
        "size:" + ("small" if pixels < 1024 else "medium" if pixels < 9216 else "large"),
    ]
    occlusion = t.get("occlusion", "unknown")
    groups.append("occlusion:" + occlusion)
    if occlusion in {"partial", "heavy"}:
        groups.append("occlusion:occluded")
    return groups


def point_ap(per_image, threshold, mode="box", max_dets=None, images=None, size=None):
    """Custom macro 101-point AP; not official COCO/LVIS/OI AP."""
    by_class, totals = defaultdict(list), Counter()
    for key, (targets, preds) in per_image.items():
        ignore_unmatched = None
        if size is not None:
            image = images[key]

            def size_ignored(row, image=image):
                pixels = area(row["box"]) * image["width"] * image["height"]
                lower, upper = size
                return not lower <= pixels < upper

            targets = [dict(t, ignore=t.get("ignore", False) or size_ignored(t)) for t in targets]
            ignore_unmatched = size_ignored
        if mode == "mask":
            preds = [p for p in preds if "mask" in p]
        if max_dets is not None:
            preds = ordered(preds)[:max_dets]
        for t in targets:
            if not t.get("ignore"):
                totals[t["category"]] += 1
        labels, _ = matches(targets, preds, threshold, mode, ignore_unmatched)
        for p, label, _, _ in labels:
            if label != "ignored":
                by_class[p["canonical"]].append((p["score"], key, p["index"], label == "tp"))
    precisions, recalls = [], []
    for category, total in totals.items():
        seq = sorted(by_class[category], key=lambda x: (-x[0], x[1], x[2]))
        tp = 0
        curve = []
        for i, (_, _, _, correct) in enumerate(seq, 1):
            tp += int(correct)
            curve.append((tp / total, tp / i))
        # Interpolated precision at 101 equally spaced recall levels.
        recalls_at_rank = [recall for recall, _ in curve]
        envelope = [precision for _, precision in curve]
        for k in range(len(envelope) - 2, -1, -1):
            envelope[k] = max(envelope[k], envelope[k + 1])
        precisions.append(
            statistics.fmean(
                envelope[pos]
                if (pos := bisect.bisect_left(recalls_at_rank, j / 100)) < len(envelope)
                else 0.0
                for j in range(101)
            )
        )
        recalls.append(tp / total)
    return mean(precisions), mean(recalls)


def ap_summary(per_image, mode="box", images=None, size=None):
    vals = [point_ap(per_image, t, mode, images=images, size=size)[0] for t in IOU_THRESHOLDS]
    result = {
        "AP50": vals[0],
        "AP50_95": mean(vals),
        "by_iou": {str(t): v for t, v in zip(IOU_THRESHOLDS, vals)},
        "AR": {
            str(n): mean(
                point_ap(per_image, t, mode, n, images=images, size=size)[1] for t in IOU_THRESHOLDS
            )
            for n in (1, 10, 100)
        },
        "method": "custom_macro_101_point; max_dets for AR applies per image",
    }
    if images is not None and size is None and mode == "box":
        result["by_size"] = {
            label: ap_summary(per_image, mode, images, bounds)
            for label, bounds in {
                "small": (0, 1024),
                "medium": (1024, 9216),
                "large": (9216, math.inf),
            }.items()
        }
    return result


def calibration_report(run, manifest, manifest_hash, labels, split):
    """ECE is unavailable unless a disjoint fit and explicitly calibrated probabilities exist."""
    config = run.get("calibration")
    if not config:
        return {
            "ece": None,
            "reason": "no calibrated probability provenance; raw score is not probability",
        }
    fit = {i["sha256"] for i in manifest["images"] if i["split"] == "calibration"}
    declared = config.get("fit_image_sha256")
    need(
        split != "calibration"
        and fit
        and isinstance(declared, list)
        and len(declared) == len(fit)
        and set(declared) == fit
        and config.get("fit_manifest_sha256") == manifest_hash
        and config.get("fit_split") == "calibration"
        and is_hash(config.get("artifact_sha256"))
        and text(config.get("method")),
        "Calibration provenance must identify the separate frozen calibration split and artifact",
    )
    scored = [
        (p.get("probability"), label == "tp") for p, label, _, _ in labels if label != "ignored"
    ]
    if not scored or any(v is None for v, _ in scored):
        return {"ece": None, "reason": "not every evaluated detection has a calibrated probability"}
    bins = []
    for i in range(10):
        items = [(v, c) for v, c in scored if min(int(v * 10), 9) == i]
        bins.append(
            {
                "lower": i / 10,
                "upper": (i + 1) / 10,
                "n": len(items),
                "mean_probability": mean(v for v, _ in items),
                "accuracy": mean(int(c) for _, c in items),
            }
        )
    ece = sum(b["n"] * abs(b["mean_probability"] - b["accuracy"]) for b in bins if b["n"]) / len(
        scored
    )
    return {
        "ece": ece,
        "n": len(scored),
        "bins": bins,
        "brier": mean((v - int(c)) ** 2 for v, c in scored),
        "method": config["method"],
        "scope": "evaluated emitted detections; not omitted objects",
    }


def group_bootstrap(by_image, images, seed, replicates=1000):
    """Finite-sample descriptive 95% intervals, resampling image groups."""
    groups = defaultdict(Counter)
    for key, row in by_image.items():
        group = groups[images[key]["group_id"]]
        group["tp"] += row["matched"]
        group["fn"] += row["unmatched_targets"]
        group["fp"] += sum(row["errors"].values())
    if len(groups) < 2:
        return {"method": "not measured: fewer than two image groups", "groups": len(groups)}
    values = list(groups.values())
    randomizer = random.Random(seed)
    metrics = defaultdict(list)
    for _ in range(replicates):
        totals = Counter()
        for row in randomizer.choices(values, k=len(values)):
            totals.update(row)
        c = counts(totals["tp"], totals["fp"], totals["fn"])
        for key in ("precision", "recall", "f1"):
            if c[key] is not None:
                metrics[key].append(c[key])
    return {
        "method": "percentile image-group bootstrap (descriptive; not a universal guarantee)",
        "groups": len(groups),
        "seed": seed,
        "replicates": replicates,
        "intervals": {
            key: {
                "lower": percentile(metrics[key], 0.025),
                "upper": percentile(metrics[key], 0.975),
                "valid_replicates": len(metrics[key]),
            }
            for key in ("precision", "recall", "f1")
        },
    }


def goal_assessment(fixed, groups, scope, split):
    """Report developmental targets, not a universal or statistical certification."""

    def get_group(name):
        return groups.get(name, {}).get("recall")

    targets = {
        "precision": (fixed.get("precision"), ">=", 0.96),
        "recall": (fixed.get("recall"), ">=", 0.96),
        "f1": (fixed.get("f1"), ">=", 0.96),
        "small_object_recall": (get_group("size:small"), ">=", 0.90),
        "occluded_object_recall": (get_group("occlusion:occluded"), ">=", 0.90),
        "false_discovery_rate": (fixed.get("false_discovery_rate"), "<=", 0.04),
        "duplicate_rate": (fixed.get("duplicate_rate"), "<=", 0.01),
    }
    details = {}
    for key, (value, direction, threshold) in targets.items():
        met = (
            None
            if value is None or scope != "exhaustive"
            else (value >= threshold if direction == ">=" else value <= threshold)
        )
        details[key] = {"value": value, "target": threshold, "comparison": direction, "met": met}
    return {
        "goals": details,
        "all_targets_met_on_this_split": bool(
            scope == "exhaustive"
            and split == "test"
            and all(row["met"] is True for row in details.values())
        ),
        "note": "Scope-specific development goals only; finite sample size, annotation reliability, "
        "unmapped predictions and deployment distribution matter. Not a universal claim.",
    }


def verify_image_bytes(manifest, image_dir, split):
    """Optional independent hash verification of original local images."""
    root = Path(image_dir).resolve()
    count = 0
    for image in manifest["images"]:
        if image["split"] != split:
            continue
        name = image.get("file")
        need(text(name) and not Path(name).is_absolute(), "Image file must be a relative path")
        path = (root / name).resolve()
        need(path.is_relative_to(root) and path.is_file(), "Image path escapes root or is absent")
        need(digest(path) == image["sha256"], "Local image content does not match frozen bytes")
        count += 1
    return count


def evaluate(manifest, run, manifest_hash, split, history=()):
    need(is_hash(manifest_hash), "Manifest SHA-256 required")
    all_images = validate_manifest(manifest, history)
    images = {k: v for k, v in all_images.items() if v["split"] == split}
    need(bool(images), "No images in requested split")
    records = validate_run(run, manifest, images, split, manifest_hash)
    point = manifest["operating_point"]
    statuses = point["statuses"]
    all_labels, per_image, by_image = [], {}, {}
    group_counts = defaultdict(Counter)
    category_counts = defaultdict(Counter)
    unmatched = Counter()
    excluded = Counter()
    reasons = Counter()
    all_eligible = 0
    raw_labels = []
    raw_statuses = Counter()
    target_total = 0
    error_examples = []
    miss_examples = []
    for key, image in sorted(images.items()):
        targets = image["annotations"]
        preds, unmapped = classify_predictions(
            records[key]["predictions"], manifest["taxonomy"], manifest["unmapped_policy"]
        )
        unmatched.update(unmapped)
        raw_statuses.update(p.get("status", "unspecified") for p in records[key]["predictions"])
        raw_labels.extend(matches(targets, preds, 0.5)[0])
        ranked = []
        for p in preds:
            if statuses is None or p.get("status", "unspecified") in statuses:
                ranked.append(p)
            else:
                excluded["status"] += 1
        active = [p for p in ranked if p["score"] >= point["score_threshold"]]
        excluded["score"] += len(ranked) - len(active)
        all_eligible += len(active)
        per_image[key] = (targets, ranked)
        labels, missed = matches(targets, active, 0.5)
        all_labels.extend(labels)
        n_gt = sum(not t.get("ignore") for t in targets)
        target_total += n_gt
        tp = sum(label == "tp" for _, label, _, _ in labels)
        error = Counter(label for _, label, _, _ in labels if label not in {"tp", "ignored"})
        reasons.update(error)
        for p, label, _, _ in labels:
            if len(error_examples) < 100 and label not in {"tp", "ignored"}:
                error_examples.append(
                    {
                        "image_id": key,
                        "category": p["category"],
                        "box": p["box"],
                        "score": p["score"],
                        "status": p.get("status", "unspecified"),
                        "reason": label,
                    }
                )
        for i in sorted(missed):
            if len(miss_examples) < 100:
                t = targets[i]
                miss_examples.append(
                    {
                        "image_id": key,
                        "category": t["category"],
                        "box": t["box"],
                        "target_id": t["id"],
                        "occlusion": t.get("occlusion", "unknown"),
                    }
                )
        by_image[key] = {
            "target_count": n_gt,
            "matched": tp,
            "unmatched_targets": len(missed),
            "eligible_predictions": len(active),
            "ignored_predictions": sum(label == "ignored" for _, label, _, _ in labels),
            "errors": dict(error) if manifest["scope"] == "exhaustive" else None,
        }
        for i, t in enumerate(targets):
            if t.get("ignore"):
                continue
            for group in group_names(t, image):
                group_counts[group]["gt"] += 1
                group_counts[group]["matched"] += int(i not in missed)
            category_counts[t["category"]]["gt"] += 1
            category_counts[t["category"]]["matched"] += int(i not in missed)
    tp = sum(label == "tp" for _, label, _, _ in all_labels)
    result = {
        "schema": VERSION,
        "manifest_sha256": manifest_hash,
        "run_id": run["run_id"],
        "provenance": {
            k: run.get(k)
            for k in ("engine_sha256", "pipeline_sha256", "model_manifests", "hardware")
        },
        "split": split,
        "scope": manifest["scope"],
        "image_count": len(images),
        "evaluation_iou": 0.5,
        "operating_point": point,
        "taxonomy_version": manifest["taxonomy_version"],
        "unmapped_prediction_counts": dict(unmatched),
        "excluded_predictions": dict(excluded),
        "eligible_predictions": all_eligible,
        "emitted_status_counts": dict(raw_statuses),
        "target_count": target_total,
        "by_image": by_image,
        "timing": timing_summary(records),
        "miss_examples": miss_examples,
        "target_recall_by_group": {
            g: {**v, "recall": ratio(v["matched"], v["gt"])} for g, v in group_counts.items()
        },
        "target_recall_by_category": {
            g: {**v, "recall": ratio(v["matched"], v["gt"])} for g, v in category_counts.items()
        },
        "leakage_check": {
            "history_manifests": len(history),
            "exact_hash_and_group_checks": "passed",
            "near_duplicate_and_training_exposure": "not established by hashes",
        },
    }
    raw_tp = sum(label == "tp" for _, label, _, _ in raw_labels)
    raw_fp = sum(label not in {"tp", "ignored"} for _, label, _, _ in raw_labels)
    result["all_emitted_diagnostic"] = (
        {
            "tp": raw_tp,
            "fn": target_total - raw_tp,
            "recall": ratio(raw_tp, target_total),
            "precision": None,
        }
        if manifest["scope"] == "selected"
        else counts(
            raw_tp,
            raw_fp,
            target_total - raw_tp,
            sum(label == "duplicate" for _, label, _, _ in raw_labels),
        )
    )
    if manifest["scope"] == "selected":
        result.update(
            fixed={
                "tp": tp,
                "fn": target_total - tp,
                "recall": ratio(tp, target_total),
                "precision": None,
                "f1": None,
                "false_discovery_rate": None,
                "duplicate_rate": None,
            },
            box_ap=None,
            mask_ap=None,
            calibration={"ece": None, "reason": "selected-target annotations"},
            error_counts=None,
            false_positives_per_image=None,
            limitations=[
                "Selected-target recall only; unmatched predictions may be valid unannotated objects."
            ],
        )
        result["goal_assessment"] = goal_assessment(
            result["fixed"], result["target_recall_by_group"], manifest["scope"], split
        )
        return result
    fp = sum(reasons.values())
    result["fixed"] = counts(tp, fp, target_total - tp, reasons["duplicate"])
    category_outcomes = defaultdict(Counter)
    status_outcomes = defaultdict(Counter)
    for p, label, _, _ in all_labels:
        category_outcomes[p["canonical"]][label] += 1
        status_outcomes[p.get("status", "unspecified")][label] += 1
    result["fixed_by_category"] = {}
    for category in sorted(set(category_counts) | set(category_outcomes)):
        outcomes = category_outcomes[category]
        result["fixed_by_category"][category] = counts(
            outcomes["tp"],
            sum(n for k, n in outcomes.items() if k not in {"tp", "ignored"}),
            category_counts[category]["gt"] - outcomes["tp"],
            outcomes["duplicate"],
        )
    result["fixed_outcomes_by_status"] = {k: dict(v) for k, v in sorted(status_outcomes.items())}
    seed = manifest.get("bootstrap_seed", 20270101)
    need(type(seed) is int, "Bootstrap seed must be an integer")
    result["group_bootstrap_95"] = group_bootstrap(by_image, images, seed)
    result["error_counts"] = dict(reasons)
    result["error_examples"] = error_examples
    result["example_limit"] = 100
    result["false_positives_per_image"] = ratio(fp, len(images))
    result["box_ap"] = ap_summary(per_image, images=images)
    # Scope for masks must cover every target, not a cherry-picked mask subset.
    if all("mask" in t for targets, _ in per_image.values() for t in targets) and target_total:
        result["mask_ap"] = ap_summary(per_image, "mask")
        result["mask_coverage"] = {
            "target_masks": target_total,
            "prediction_masks": sum("mask" in p for _, ps in per_image.values() for p in ps),
        }
    else:
        result["mask_ap"] = None
        result["mask_coverage"] = {"reason": "exhaustive common-raster target masks not available"}
    result["calibration"] = calibration_report(run, manifest, manifest_hash, all_labels, split)
    result["limitations"] = [
        "Custom scoped diagnostics, not official COCO/LVIS/Open Images AP.",
        "Size strata use original-image bounding-box pixel area, not official mask area.",
        "Occlusion recall limited to explicitly annotated targets; unknown labels are reported.",
        "AP/AR rank raw scores; they are not calibrated probabilities.",
    ]
    result["goal_assessment"] = goal_assessment(
        result["fixed"], result["target_recall_by_group"], manifest["scope"], split
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--split", choices=sorted(SPLITS), required=True)
    parser.add_argument("--history", type=Path, action="append", default=[])
    parser.add_argument("--images", type=Path, help="Verify actual original image SHA-256 bytes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    run = json.loads(args.predictions.read_text())
    report = evaluate(
        manifest,
        run,
        digest(args.manifest),
        args.split,
        [json.loads(p.read_text()) for p in args.history],
    )
    report["verified_local_image_count"] = (
        verify_image_bytes(manifest, args.images, args.split) if args.images else None
    )
    report["input_sha256"] = {
        "predictions": digest(args.predictions),
        "history": [digest(p) for p in args.history],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"fixed": report["fixed"], "box_ap": report["box_ap"]}, indent=2))


if __name__ == "__main__":
    main()
