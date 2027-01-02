"""Independent multiview proposal admission learned on real detector outputs.

This research pipeline does not change deployed inference. The candidate adds
full-coverage fine crops, learns instance evidence from real predicted boxes,
and freezes a rank/operating point on validation before test inference.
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

from scripts import evaluate_adaptive_proposals as prior
from scripts.analyze_proposal_verifier import counts, paired_bootstrap, proposal_ceiling
from scripts.evaluate_official import coco_eval, coco_mapping, mapped_detections
from scripts.evaluate_quality import box_iou
from scripts.evaluate_region_probe_detector import CLASS_INDEX
from scripts.train_proposal_verifier import fit, logit, official_training_targets, predict, sigmoid
from scripts.train_region_probe import digest, fingerprint, write_json
from visual_core.model_registry import MODELS, verify
from visual_core.source_specialization import COCO_NAMES
from visual_core.tiling import area, fuse, overlap, remap, tile_grid

SEED = 20270106
SIZES = {"train": 64, "validation": 24, "test": 40}
FLOOR = 0.30
BASE_THRESHOLD = 0.50
FINE_SIDE = 224
FINE_BUDGET = 6
LEARNED_WEIGHTS = (0.50, 1.0)
THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60)
FEATURES = (
    "raw_score_logit",
    "log_area",
    "log_aspect",
    "truncated",
    "global",
    "fine",
    "global_support",
    "uniform_support",
    "fine_support",
    "log_distinct_support_views",
    "larger_same_class_containment",
    "higher_different_class_overlap",
    "higher_same_class_overlap",
    "margin_to_view_edge",
)


def select_images(metadata, annotation_data, docs):
    excluded, hashes, fingerprints, references = prior.prior_references(docs)
    for path in (
        docs / "proposal-verifier-selection.json",
        docs / "adaptive-proposals/selection.json",
        docs / "complementary-dino/selection.json",
    ):
        previous = json.loads(path.read_text())
        references[str(path.relative_to(docs))] = digest(path)
        excluded.update(previous["excluded_image_ids"])
        for split in previous["splits"].values():
            for row in split:
                excluded.add(row["image_id"])
                hashes.add(row["sha256"])
                fingerprints.add(int(row["dhash"], 16))
    ids = [row["image_id"] for row in metadata]
    valid = {row["id"]: row for row in annotation_data["images"]}
    for row in metadata:
        if row["image_id"] in excluded:
            hashes.add(row["sha256"])
            fingerprints.add(row["dhash"])
    historic = set(fingerprints)
    exclusions = sorted(excluded)
    order = [i for i, image_id in enumerate(ids) if image_id in valid and image_id not in excluded]
    random.Random(SEED).shuffle(order)
    selected, splits = [], {}
    cursor = 0
    for split, count in SIZES.items():
        rows = []
        while len(rows) < count and cursor < len(order):
            i = order[cursor]
            cursor += 1
            row = metadata[i]
            image_id, sha, dhash = row["image_id"], row["sha256"], row["dhash"]
            if image_id in excluded or sha in hashes:
                continue
            if row["size"] != (valid[image_id]["width"], valid[image_id]["height"]):
                raise ValueError("Unexpected official image dimensions")
            if any((dhash ^ old).bit_count() <= 4 for old in fingerprints):
                continue
            excluded.add(image_id)
            hashes.add(sha)
            fingerprints.add(dhash)
            selected.append(dhash)
            rows.append({"row": i, "image_id": image_id, "sha256": sha, "dhash": f"{dhash:016x}"})
        if len(rows) != count:
            raise ValueError(f"Insufficient disjoint {split} images")
        splits[split] = rows
    return {
        "schema": "visual-multiview-admission-v1",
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


def small_row(r):
    return {
        k: r[k]
        for k in ("kind", "category", "score", "box", "source", "tile", "edge_truncated")
        if k in r
    }


def infer(engine, image):
    start = time.perf_counter()
    global_rows = [dict(r, source="global") for r in engine._detect(image, FLOOR)]
    uniform = prior.uniform_plan(image, global_rows)
    raw_base = global_rows.copy()
    for tile in uniform:
        with image.crop(tile.bounds()) as crop:
            raw_base += [
                dict(remap(r, tile, *image.size), source="uniform")
                for r in engine._detect(crop, FLOOR)
            ]
    baseline = fuse(raw_base) if uniform else raw_base
    elapsed_base = time.perf_counter() - start
    # Full coverage at finer resolution, not texture-only hotspots or a
    # requirement that two correlated crops agree before a proposal is scored.
    fine = tile_grid(*image.size, FINE_SIDE, 0.25, FINE_BUDGET) if max(image.size) >= 480 else []
    fine = [tile for tile in fine if tile not in uniform]
    raw = raw_base.copy()
    for tile in fine:
        with image.crop(tile.bounds()) as crop:
            raw += [
                dict(remap(r, tile, *image.size), source="fine")
                for r in engine._detect(crop, FLOOR)
            ]
    pool = fuse(raw) if uniform or fine else raw
    return {
        "global": global_rows,
        "baseline_raw": raw_base,
        "baseline": baseline,
        "candidate_raw": raw,
        "pool": pool,
    }, {
        "baseline_seconds": elapsed_base,
        "candidate_seconds": time.perf_counter() - start,
        "baseline_passes": 1 + len(uniform),
        "candidate_passes": 1 + len(uniform) + len(fine),
        "fine_tiles": [tile.bounds() for tile in fine],
        "uniform_tiles": [tile.bounds() for tile in uniform],
    }


def features(pool, raw):
    """Use only inference geometry and correlated source evidence, no GT or image IDs."""
    result = []
    for row in pool:
        a = row["box"]
        w, h = a[2] - a[0], a[3] - a[1]
        view = (row["source"], tuple(row.get("tile", ())))
        max_support = {k: 0.0 for k in ("global", "uniform", "fine")}
        support_views = set()
        contained, different, same = 0.0, 0.0, 0.0
        for other in raw:
            other_view = (other["source"], tuple(other.get("tile", ())))
            b = other["box"]
            iou = box_iou(a, b)
            if row["category"] == other["category"]:
                # Exclude own view and internal-edge-fragment support.
                if other_view != view and iou >= 0.40 and not other.get("edge_truncated"):
                    max_support[other["source"]] = max(max_support[other["source"]], other["score"])
                    support_views.add(other_view)
                if other["score"] > row["score"]:
                    same = max(same, iou)
                    if area(b) > 1.25 * area(a):
                        contained = max(contained, overlap(a, b) / area(a))
            elif other["score"] > row["score"]:
                different = max(different, iou)
        x1, y1, x2, y2 = row.get("tile", [0, 0, 1, 1])
        margin = min(
            (a[0] - x1) / (x2 - x1),
            (a[1] - y1) / (y2 - y1),
            (x2 - a[2]) / (x2 - x1),
            (y2 - a[3]) / (y2 - y1),
        )
        onehot = np.zeros(len(COCO_NAMES))
        onehot[CLASS_INDEX[row["category"]]] = 1
        result.append(
            np.r_[
                [
                    logit(row["score"]),
                    np.log(max(w * h, 1e-8)),
                    np.log(w / h),
                    float(row.get("edge_truncated", False)),
                    float(row["source"] == "global"),
                    float(row["source"] == "fine"),
                    max_support["global"],
                    max_support["uniform"],
                    max_support["fine"],
                    np.log1p(len(support_views)),
                    contained,
                    different,
                    same,
                    margin,
                ],
                onehot,
            ]
        )
    return np.asarray(result, dtype=float).reshape(-1, len(FEATURES) + len(COCO_NAMES))


def capture(captures, groups, engine, checkpoint):
    data = {k: [] for k in ("global", "baseline_raw", "baseline", "candidate_raw", "pool")}
    timings = []
    for i, group in enumerate(groups, 1):
        raw = (captures / f"{group['image_id']}.image").read_bytes()
        if hashlib.sha256(raw).hexdigest() != group["sha256"]:
            raise ValueError("Frozen capture changed")
        saved = checkpoint / f"{group['image_id']}.json"
        if saved.is_file():
            record = json.loads(saved.read_text())
            if record["source_sha256"] != group["sha256"] or set(record["predictions"]) != set(
                data
            ):
                raise ValueError("Checkpoint image or proposal pool changed")
            timing = record["timing"]
            predictions = record["predictions"]
        else:
            with Image.open(io.BytesIO(raw)) as original, original.convert("RGB") as image:
                rows, timing = infer(engine, image)
                predictions = {
                    key: {
                        "image_id": group["image_id"],
                        "width": image.width,
                        "height": image.height,
                        "predictions": [small_row(r) for r in items],
                    }
                    for key, items in rows.items()
                }
            write_json(
                saved,
                {"source_sha256": group["sha256"], "predictions": predictions, "timing": timing},
            )
        for key, row in predictions.items():
            if row["image_id"] != group["image_id"]:
                raise ValueError("Checkpoint alignment differs")
            data[key].append(row)
        timings.append(dict(timing, image_id=group["image_id"]))
        print(
            f"{i}/{len(groups)} images, {sum(t['candidate_seconds'] for t in timings):.1f}s detector time",
            flush=True,
        )
    return data, timings


def feature_groups(data):
    return [
        features(pool["predictions"], raw["predictions"])
        for pool, raw in zip(data["pool"], data["candidate_raw"], strict=True)
    ]


def fit_head(data, annotations):
    mapping = coco_mapping(json.loads(annotations.read_text())["categories"])
    labels, types = official_training_targets(data["pool"], annotations, mapping)
    x = np.concatenate(feature_groups(data))
    if len(labels) != len(x):
        raise ValueError("Training label alignment differs")
    eligible = labels >= 0
    return fit(x[eligible], labels[eligible]), types


def rank(data, groups, head, weight):
    if weight == 0:
        return data["pool"]
    result = []
    for rec, x in zip(data["pool"], groups, strict=True):
        rows = [dict(row) for row in rec["predictions"]]
        if rows:
            scores = sigmoid(
                (1 - weight) * logit(np.array([r["score"] for r in rows]))
                + weight * predict(x, head)
            )
            for row, score in zip(rows, scores, strict=True):
                row["original_detector_score"] = row["score"]
                row["score"] = float(score)
                row["score_type"] = "experimental_learned_rank_not_calibrated_probability"
        result.append(dict(rec, predictions=rows))
    return result


def measure(annotations, records, threshold):
    mapping = coco_mapping(json.loads(annotations.read_text())["categories"])
    rows, unmapped = mapped_detections(records, {r["image_id"]: r for r in records}, mapping)
    if unmapped:
        raise ValueError("Unexpected taxonomy")
    with contextlib.redirect_stdout(io.StringIO()):
        result = coco_eval(annotations, rows, [r["image_id"] for r in records], threshold)
    total = result["fixed_score"]["by_area"]["all"]
    tp, fp, fn = (total[k] for k in ("tp", "fp", "fn"))
    total["f1"] = 2 * tp / max(1, 2 * tp + fp + fn)
    total["fdr"] = fp / max(1, tp + fp)
    return result


def choose(data, annotations, head):
    base = measure(annotations, data["baseline"], BASE_THRESHOLD)
    groups = feature_groups(data)
    candidates = []
    for weight in (0.0, *LEARNED_WEIGHTS):
        ranked = rank(data, groups, head, weight)
        for threshold in THRESHOLDS:
            result = measure(annotations, ranked, threshold)
            candidates.append(
                {
                    "weight": weight,
                    "threshold": threshold,
                    "result": result,
                    "gate": prior.gate(base, result),
                }
            )

    def key(c):
        return (
            c["gate"]["passed"],
            c["result"]["fixed_score"]["by_area"]["all"]["f1"],
            c["result"]["metrics"]["AP"],
            -c["weight"],
        )

    control = max((x for x in candidates if x["weight"] == 0), key=key)
    selected = max((x for x in candidates if x["weight"] > 0), key=key)
    return {
        "candidate": {k: selected[k] for k in ("weight", "threshold")},
        "control": {k: control[k] for k in ("weight", "threshold")},
    }, candidates


def describe(data, annotations, head, selection, timings):
    groups = feature_groups(data)
    records = {"baseline": data["baseline"], "global": data["global"]}
    thresholds = {"baseline": BASE_THRESHOLD, "global": BASE_THRESHOLD}
    for k in ("candidate", "control"):
        rule = selection[k]
        records[k] = rank(data, groups, head, rule["weight"])
        thresholds[k] = rule["threshold"]
    metrics = {k: measure(annotations, v, thresholds[k]) for k, v in records.items()}
    b, bc, br = counts(annotations, records["baseline"], BASE_THRESHOLD)
    c, cc, cr = counts(annotations, records["candidate"], thresholds["candidate"])
    for k, by_image in (("baseline", b), ("candidate", c)):
        expected = metrics[k]["fixed_score"]["by_area"]["all"]
        if np.asarray(list(by_image.values())).sum(axis=0).tolist() != [
            expected[x] for x in ("tp", "fp", "fn")
        ]:
            raise ValueError("Paired count mismatch")
    return {
        "metrics": metrics,
        "gate": prior.gate(metrics["baseline"], metrics["candidate"]),
        "control_gate": prior.gate(metrics["baseline"], metrics["control"]),
        "ceilings": {
            k: proposal_ceiling(annotations, data[k])
            for k in ("global", "baseline_raw", "baseline", "candidate_raw", "pool")
        },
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
                "total": float(sum(r[k] for r in timings)),
                "median": float(np.median([r[k] for r in timings])),
                "p95": float(np.percentile([r[k] for r in timings], 95)),
            }
            for k in (
                "baseline_seconds",
                "candidate_seconds",
                "baseline_passes",
                "candidate_passes",
            )
        },
    }, records


def prepare_captures(val, annotations, captures):
    """Image selection and extraction run separately to bound inference RSS."""
    import pyarrow.parquet as pq

    if captures.exists() and any(captures.iterdir()):
        raise ValueError("Prepared capture directory must be empty")
    parquet = pq.ParquetFile(val)
    metadata = []
    # Iterate bounded batches; never hold the whole image table in RAM.
    for batch in parquet.iter_batches(
        batch_size=24, columns=["image_id", "image"], use_threads=False
    ):
        for row in batch.to_pylist():
            raw = row["image"]["bytes"]
            with Image.open(io.BytesIO(raw)) as im:
                metadata.append(
                    {
                        "image_id": row["image_id"],
                        "size": im.size,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "dhash": fingerprint(im),
                    }
                )
    data = json.loads(annotations.read_text())
    selection = select_images(
        metadata, data, Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
    )
    write_json(captures / "selection.json", selection)
    write_json(captures / "annotations.json", prior.annotation_subset(data, selection))
    del data
    selected = {r["image_id"]: r for rows in selection["splits"].values() for r in rows}
    for batch in parquet.iter_batches(
        batch_size=24, columns=["image_id", "image"], use_threads=False
    ):
        for row in batch.to_pylist():
            group = selected.pop(row["image_id"], None)
            if group is None:
                continue
            raw = row["image"]["bytes"]
            if hashlib.sha256(raw).hexdigest() != group["sha256"]:
                raise ValueError("Frozen capture changed")
            (captures / f"{group['image_id']}.image").write_bytes(raw)
    if selected:
        raise ValueError("Missing selected source captures")
    print("Prepared frozen source captures", digest(captures / "selection.json"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--captures", required=True, type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--threads", default=2, type=int)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue the exact frozen trial from image checkpoints",
    )
    args = p.parse_args()
    if (
        digest(args.val) != prior.SHARD_HASHES["val"]
        or digest(args.annotations) != prior.ANNOTATION_SHA
    ):
        raise ValueError("Unverified public data revisions")
    if args.prepare_only:
        prepare_captures(args.val, args.annotations, args.captures)
        return
    if args.models is None or args.out is None:
        p.error("--models and --out are required for inference")
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise ValueError("Output must be empty unless resuming exact frozen trial")
    selection = json.loads((args.captures / "selection.json").read_text())
    if (
        selection["shard_sha256"] != prior.SHARD_HASHES["val"]
        or selection["annotation_sha256"] != prior.ANNOTATION_SHA
    ):
        raise ValueError("Prepared capture source differs")
    if args.resume and json.loads((args.out / "selection.json").read_text()) != selection:
        raise ValueError("Resume capture selection differs")
    write_json(args.out / "selection.json", selection)
    ann = args.out / "annotations.json"
    # Verify prepared annotation subset against the pinned full official source before Torch loads.
    data = json.loads(args.annotations.read_text())
    subset = prior.annotation_subset(data, selection)
    if subset != json.loads((args.captures / "annotations.json").read_text()):
        raise ValueError("Prepared annotations differ")
    write_json(ann, subset)
    del data, subset
    import gc

    gc.collect()
    model = verify(args.models, "detector")
    import torch
    import transformers

    from visual_core.config import Settings
    from visual_core.engine import Engine

    frozen = {
        "selection_sha256": digest(args.out / "selection.json"),
        "software_sha256": digest(__file__),
        "base_threshold": BASE_THRESHOLD,
        "floor": FLOOR,
        "fine_side": FINE_SIDE,
        "fine_budget": FINE_BUDGET,
        "features": list(FEATURES),
        "weights": list(LEARNED_WEIGHTS),
        "thresholds": list(THRESHOLDS),
        "gate": "additional 2 TP and nondecreasing precision/recall/small recall/AP on validation and test",
        "threads": args.threads,
    }
    if args.resume and json.loads((args.out / "frozen-protocol.json").read_text()) != frozen:
        raise ValueError("Resume protocol differs")
    write_json(args.out / "frozen-protocol.json", frozen)
    print("Frozen protocol", digest(args.out / "frozen-protocol.json"), flush=True)
    engine = Engine(
        Settings(models=args.models, tokens={"pilot": "x" * 32}, threads=args.threads, device="cpu")
    )
    train, timing = capture(
        args.captures, selection["splits"]["train"], engine, args.out / "checkpoint/train"
    )
    write_json(args.out / "train-rows.json", train)
    write_json(args.out / "train-timings.json", timing)
    head, types = fit_head(train, ann)
    head_json = {k: v.tolist() for k, v in head.items()}
    if (args.out / "head.json").is_file() and json.loads(
        (args.out / "head.json").read_text()
    ) != head_json:
        raise ValueError("Resume learned head differs")
    write_json(args.out / "head.json", head_json)
    del train
    print("Training target types", types, flush=True)
    validation, vt = capture(
        args.captures, selection["splits"]["validation"], engine, args.out / "checkpoint/validation"
    )
    choice, candidates = choose(validation, ann, head)
    write_json(args.out / "validation-candidates.json", candidates)
    choice_file = args.out / "frozen-choice.json"
    frozen_choice = {
        "head_sha256": digest(args.out / "head.json"),
        "protocol_sha256": digest(args.out / "frozen-protocol.json"),
        "selection": choice,
    }
    if choice_file.is_file() and json.loads(choice_file.read_text()) != frozen_choice:
        raise ValueError("Resume selection differs; do not change a held-out operating point")
    write_json(choice_file, frozen_choice)
    print("Frozen selection BEFORE held-out inference", choice, digest(choice_file), flush=True)
    report = {
        "scope": "Closed COCO RT-DETR branch pilot, not complete Visual recognition",
        "model": MODELS["detector"],
        "model_manifest_sha256": digest(model / "visual-manifest.json"),
        "protocol_sha256": digest(args.out / "frozen-protocol.json"),
        "choice_sha256": digest(choice_file),
        "training_target_types": types,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "threads": args.threads,
        "enabled_in_production": False,
    }
    for split, rows, times in (("validation", validation, vt),):
        write_json(args.out / f"{split}-rows.json", rows)
        write_json(args.out / f"{split}-timings.json", times)
        report[split], _ = describe(rows, ann, head, choice, times)
    write_json(args.out / "validation-report.json", report["validation"])
    del validation
    test, tt = capture(
        args.captures, selection["splits"]["test"], engine, args.out / "checkpoint/test"
    )
    write_json(args.out / "test-rows.json", test)
    write_json(args.out / "test-timings.json", tt)
    report["test"], final = describe(test, ann, head, choice, tt)
    write_json(args.out / "test-predictions.json", final)
    report["both_gates_passed"] = (
        report["validation"]["gate"]["passed"] and report["test"]["gate"]["passed"]
    )
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write_json(args.out / "report.json", report)
    print("Completed", report["both_gates_passed"], flush=True)


if __name__ == "__main__":
    main()
