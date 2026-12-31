"""Audit the immutable PR17 prediction archives and derive omitted scoped metrics.

No inference. Optionally recompute official COCO metrics if exact frozen subset
annotations are supplied; without them official counts are archived, not re-evaluated.
"""

import argparse
import contextlib
import importlib.metadata
import io
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from scripts.evaluate_quality import box_iou, box_ok, counts, digest, matches, need, number, ratio

COCO_PAIR = "source-specialization-independent-coco-pair.json"
COCO_SELECTION = "source-specialization-independent-coco-selection.json"
EVENT_ANNOTATION = "source-specialization-fresh-event-annotations.json"
EVENT_RUNS = {
    "baseline": "source-specialization-independent-event-baseline.json",
    "candidate": "source-specialization-independent-event-candidate.json",
}


def validate_count(row):
    tp, fp, fn, gt = (row[k] for k in ("tp", "fp", "fn", "gt"))
    need(all(type(v) is int and v >= 0 for v in (tp, fp, fn, gt)), "Invalid official counts")
    need(tp + fn == gt, "Inconsistent official target counts")
    result = counts(tp, fp, fn)
    for k in ("precision", "recall"):
        observed, derived = row[k], result[k]
        need(
            (observed is None and derived is None)
            or (observed is not None and derived is not None and math.isclose(observed, derived)),
            f"Archived official {k} is inconsistent",
        )
    # No match-level official duplicate labels are archived.
    result["duplicates"] = None
    result["duplicate_rate"] = None
    result["gt"] = gt
    result["ignored_detections"] = row["ignored_detections"]
    return result


def normalized_records(records, selection, mapping):
    need(
        [r["image_id"] for r in records] == selection["image_ids"],
        "Record image selection mismatch",
    )
    signatures, unmapped, raw_counts = [], Counter(), []
    for record, source in zip(records, selection["images"]):
        need(
            record["image_id"] == source["image_id"] and record["image_sha256"] == source["sha256"],
            "Archived prediction image hash mismatch",
        )
        mapped = []
        raw_count = 0
        for p in record["predictions"]:
            if p.get("kind") != "object" or p.get("box") is None:
                continue
            need(box_ok(p["box"]) and number(p["score"], 0, 1), "Invalid frozen geometry or score")
            raw_count += 1
            if p["category"] not in mapping:
                unmapped[p["category"]] += 1
                continue
            mapped.append((p["category"], p["box"], p["score"], p.get("model"), p.get("revision")))
        signatures.append(mapped)
        raw_counts.append(raw_count)
    return signatures, dict(unmapped), raw_counts


def exact_official_replay(path, paired, records, selection, archive):
    from scripts.evaluate_official import coco_eval, mapped_detections

    need(
        digest(path) == selection["subset_annotation_sha256"],
        "Exact frozen subset annotation bytes required",
    )
    annotations = json.loads(path.read_text())
    image_map = {r["id"]: r for r in annotations["images"]}
    ids = selection["image_ids"]
    need(set(image_map) == set(ids), "Official subset ID mismatch")
    rows, unmapped = mapped_detections(records, image_map, paired["mapping"])
    need(unmapped == archive["unmapped_prediction_counts"], "Official remapping mismatch")
    with contextlib.redirect_stdout(io.StringIO()):
        fixed = coco_eval(path, rows, ids, 0.5)
        emitted = coco_eval(path, rows, ids, 0.0)
    for k, v in archive["metrics"].items():
        actual = fixed["metrics"][k]
        need(
            actual == v
            or (actual is not None and v is not None and math.isclose(actual, v, rel_tol=1e-10)),
            f"Official replay differs for {k}",
        )
    need(fixed["fixed_score"] == archive["fixed_score"], "Official fixed-score replay differs")
    need(emitted["fixed_score"] == archive["all_emitted"], "Official all-emitted replay differs")
    return "official evaluator rerun on exact annotation hash and raw predictions; no inference"


def scoped_duplicate_diagnostic(annotations, records, mapping):
    """Custom class-aware duplicate/error accounting, not an official COCO metric."""
    data = json.loads(annotations.read_text())
    images = {im["id"]: im for im in data["images"]}
    inverse = {v: k for k, v in mapping.items()}
    gt = {key: [] for key in images}
    for ann in data["annotations"]:
        im = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        box = [x / im["width"], y / im["height"], (x + w) / im["width"], (y + h) / im["height"]]
        # COCO annotations can extend beyond image boundaries. Clip only this
        # custom diagnostic; official metrics above use unmodified annotations.
        box = [max(0.0, min(1.0, v)) for v in box]
        need(box_ok(box), "Invalid target box in custom COCO duplicate diagnostic")
        gt[ann["image_id"]].append(
            {
                "id": str(ann["id"]),
                "category": inverse[ann["category_id"]],
                "box": box,
                "ignore": bool(ann.get("iscrowd")),
            }
        )
    result = {}
    for threshold in (0.5, 0.0):
        totals = Counter()
        category_outcomes = {}
        for row in records:
            preds = [
                dict(p, canonical=p["category"], index=i)
                for i, p in enumerate(row["predictions"])
                if p.get("kind") == "object"
                and p.get("box") is not None
                and p["category"] in mapping
                and p["score"] >= threshold
            ]
            labels, misses = matches(gt[row["image_id"]], preds, 0.5)
            totals.update(label for _, label, _, _ in labels)
            totals["fn"] += len(misses)
            for pred, label, _, _ in labels:
                category_outcomes.setdefault(pred["canonical"], Counter())[label] += 1
            for index in misses:
                category_outcomes.setdefault(gt[row["image_id"]][index]["category"], Counter())[
                    "fn"
                ] += 1
        tp, fn = totals["tp"], totals["fn"]
        fp = sum(n for k, n in totals.items() if k not in {"tp", "fn", "ignored"})
        result[str(threshold)] = {
            **counts(tp, fp, fn, totals["duplicate"]),
            "error_counts": dict(totals),
            "false_positives_per_image": ratio(fp, len(images)),
            "by_category": {
                key: counts(
                    c["tp"],
                    sum(v for k, v in c.items() if k not in {"tp", "ignored", "fn"}),
                    c["fn"],
                    c["duplicate"],
                )
                for key, c in sorted(category_outcomes.items())
            },
        }
    return {
        "scope": "custom mapped-box diagnostic, clipped GT, IoU-based ignore; not official COCO duplicate metric",
        "results_by_raw_score_threshold": result,
    }


def coco_summary(root, annotation=None):
    pair = json.loads((root / COCO_PAIR).read_text())
    selection = json.loads((root / COCO_SELECTION).read_text())
    need(pair["complete"] is True, "Archive incomplete")
    need(digest(root / COCO_SELECTION) == pair["selection_sha256"], "Selection digest mismatch")
    need(
        pair["annotation_sha256"] == selection["subset_annotation_sha256"],
        "Annotation digest mismatch",
    )
    ids = selection["image_ids"]
    need(pair["image_ids"] == ids and ids == sorted(set(ids)), "Image selection mismatch")
    need(not set(ids).intersection(selection["excluded_image_ids"]), "Known prior image IDs leaked")
    need(
        len(ids) == selection["sample_size"] == len(selection["images"]),
        "Invalid archive sample size",
    )
    mapping = pair["mapping"]
    need(
        len(mapping) == len(set(mapping.values())) == 80,
        "Expected explicit one-to-one COCO mapping",
    )
    summary, signatures = {}, {}
    for key in ("baseline", "candidate"):
        archived = pair[key]
        rows = pair[key + "_records"]
        sig, unmapped, raw = normalized_records(rows, selection, mapping)
        signatures[key] = sig
        need(
            sum(map(len, sig)) == archived["mapped_detection_count"]
            and unmapped == archived["unmapped_prediction_counts"],
            "Raw mapped archive count mismatch",
        )
        fixed = {
            name: validate_count(row) for name, row in archived["fixed_score"]["by_area"].items()
        }
        all_emitted = {
            name: validate_count(row) for name, row in archived["all_emitted"]["by_area"].items()
        }
        summary[key] = {
            "mapped_raw_predictions": sum(map(len, sig)),
            "unmapped_raw_predictions": sum(unmapped.values()),
            "localized_raw_predictions": sum(raw),
            "fixed_score_0.5": fixed,
            "all_emitted": all_emitted,
            "official_bbox_ap_ar_archived": archived["metrics"],
            "custom_duplicate_diagnostic": scoped_duplicate_diagnostic(annotation, rows, mapping)
            if annotation
            else None,
            "evaluation_status": exact_official_replay(annotation, pair, rows, selection, archived)
            if annotation
            else "archived official counts/AP; raw records and count consistency audited, annotation bytes not supplied",
        }
    need(signatures["baseline"] == signatures["candidate"], "Exact closed-output invariant failed")
    times = pair["timings"]
    need([r["image_id"] for r in times] == ids, "Archived timing image coverage differs")
    need(
        all(number(r["seconds"]) and number(r["extra_stage_seconds"]) for r in times),
        "Invalid frozen timing values",
    )
    return {
        "dataset": selection["dataset"],
        "sample_size": len(ids),
        "image_ids": ids,
        "annotation_sha256": pair["annotation_sha256"],
        "selection_sha256": pair["selection_sha256"],
        "known_prior_ids_checked": len(selection["excluded_image_ids"]),
        "scope": "80 mapped COCO classes only; unknown open-vocabulary categories unscored",
        "closed_predictions_identical": True,
        "runs": summary,
        "paired_resource_observations": {
            "note": "actual shared-stage historical CPU timings; neither isolated baseline latency nor a new benchmark",
            "cold_first_seconds": times[0]["seconds"],
            "warm_median_seconds": statistics.median(t["seconds"] for t in times[1:]),
            "median_extra_stage_seconds": statistics.median(
                t["extra_stage_seconds"] for t in times[1:]
            ),
            "process_peak_rss_bytes": pair["provenance"]["peak_rss_bytes"],
            "vram_bytes": None,
        },
        "not_measured": [
            "official duplicates (a separate custom diagnostic is available when annotations supplied)",
            "mask AP",
            "occlusion strata",
            "calibration",
            "open-vocabulary overall precision",
        ],
    }


def event_match(predictions, image):
    # Reproduce historical selected-target policy (IoU-greedy with deterministic
    # descending index tie-break), rather than quietly replacing it with a new metric.
    w, h = image["review_size"]
    choices = []
    for i, t in enumerate(image["targets"]):
        box = [v / (w if k % 2 == 0 else h) for k, v in enumerate(t["box"])]
        need(box_ok(box), "Invalid archived target box")
        for j, p in enumerate(predictions):
            if p.get("box") and p["category"] in t["categories"]:
                need(box_ok(p["box"]), "Invalid archived prediction box")
                choices.append((box_iou(box, p["box"]), i, j))
    target_matches, pred_matches = set(), set()
    for overlap, i, j in sorted(choices, reverse=True):
        if overlap >= 0.5 and i not in target_matches and j not in pred_matches:
            target_matches.add(i)
            pred_matches.add(j)
    return len(target_matches), len(image["targets"])


def event_summary(root):
    annotation = json.loads((root / EVENT_ANNOTATION).read_text())
    images = {r["file"]: r for r in annotation["images"]}
    runs = {}
    for role, filename in EVENT_RUNS.items():
        data = json.loads((root / filename).read_text())
        need(set(data["results"]) == set(images), "Frozen event image coverage mismatch")
        matched = total = 0
        by_image = {}
        for key, image in images.items():
            raw = data["results"][key]
            need(raw["source"] == image, "Frozen annotation or image source metadata differs")
            a, b = event_match(raw["predictions"], image)
            need(
                raw["selected_match"]["matched"] == a
                and raw["selected_match"]["selected_targets"] == b,
                "Recomputed selected target count differs from frozen archive",
            )
            matched += a
            total += b
            by_image[key] = {
                "matched": a,
                "selected_targets": b,
                "recall": ratio(a, b),
                "image_sha256": image["sha256"],
                "source": image["source"],
                "license": image["license"],
                "author": image["author"],
            }
        runs[role] = {
            "selected_matches": matched,
            "selected_targets": total,
            "selected_target_recall": ratio(matched, total),
            "by_image": by_image,
            "precision": None,
            "f1": None,
            "ap": None,
            "duplicate_rate": None,
        }
    return {
        "image_count": len(images),
        "scope": "selected targets only, annotations are not exhaustive",
        "evaluation_status": "actual archived predictions re-matched to frozen target boxes and category aliases",
        "runs": runs,
    }


def build(root, annotation=None):
    files = [COCO_PAIR, COCO_SELECTION, EVENT_ANNOTATION, *EVENT_RUNS.values()]
    return {
        "schema": "visual-quality-archive-v1",
        "official_replay": {
            "performed": annotation is not None,
            "pycocotools_version": importlib.metadata.version("pycocotools")
            if annotation
            else None,
        },
        "source_sha256": {f: digest(root / f) for f in files},
        "disclaimer": "Historical PR17 replay/audit only. Not a new inference run or universal accuracy claim.",
        "coco": coco_summary(root, annotation),
        "events": event_summary(root),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("docs/benchmarks"))
    parser.add_argument("--coco-annotations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.archive, args.coco_annotations)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Archived COCO predictions and event selected-target results verified.")


if __name__ == "__main__":
    main()
