"""Post-hoc descriptive default-overlay error attribution, never selects thresholds.

Use the official class-aware matching on emitted and visible subsets, then
trace matched ground truths that have no visible match. A hidden true-positive
box may not imply a hidden target if another visible box matches that target.
"""

import argparse
import contextlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.evaluate_official import coco_mapping, mapped_detections
from scripts.train_region_probe import write_json
from visual_web.visualization import default_visible


def decisions(p):
    """Explain exact reasons for a row hidden by existing visibility logic."""
    if default_visible(p):
        return []
    reasons = []
    evidence = p.get("evidence_level")
    margin = (p.get("crop_evidence") or {}).get("raw_similarity_margin")
    if evidence not in ("candidate", "not_assessed"):
        reasons.append(f"evidence_{evidence}")
    if isinstance(margin, (int, float)) and margin <= -0.08:
        reasons.append("strong_crop_semantic_disagreement")
    if p.get("score_type") != "detector_score":
        reasons.append("not_primary_detector_score")
    if p["score"] < 0.75:
        reasons.append("native_score_below_strong_primary_convention")
    if p.get("competing_labels"):
        reasons.append("competing_labels")
    if p.get("edge_truncated"):
        reasons.append("internal_crop_edge_truncated")
    if evidence == "not_assessed":
        reasons.append(
            "person_excluded_from_crop_embedding"
            if p["category"] == "object.other.person"
            else "no_crop_assessment"
        )
    if not reasons:
        raise ValueError("Cannot explain actual hidden visibility decision")
    return reasons


def official_matches(rows, annotations, branch, visible):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    data = json.loads(annotations.read_text())
    mapping = coco_mapping(data["categories"])
    sizes = {r["id"]: (r["width"], r["height"]) for r in data["images"]}
    records, provenance = [], []
    for r in rows:
        width, height = sizes[r["image_id"]]
        items = [
            p
            for p in r[branch]["predictions"]
            if p.get("kind") == "object"
            and p.get("box") is not None
            and p["category"] in mapping
            and (not visible or default_visible(p))
        ]
        provenance.extend((r["image_id"], p) for p in items)
        records.append(
            {"image_id": r["image_id"], "width": width, "height": height, "predictions": items}
        )
    det, unmapped = mapped_detections(records, {r["image_id"]: r for r in records}, mapping)
    if unmapped or len(det) != len(provenance):
        raise ValueError("Matching projection differs")
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotations))
        if det:
            dt = gt.loadRes(det)
        else:
            dt = COCO()
            dt.dataset = {
                "images": gt.dataset["images"],
                "categories": gt.dataset["categories"],
                "annotations": [],
            }
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = [r["image_id"] for r in records]
        evaluator.evaluate()
    iou_index = next(i for i, t in enumerate(evaluator.params.iouThrs) if np.isclose(t, 0.5))
    matched, evaluated = {}, []
    for er in evaluator.evalImgs:
        if er is None or list(er["aRng"]) != list(evaluator.params.areaRng[0]):
            continue
        for idx, identifier in enumerate(er["dtIds"]):
            if er["dtIgnore"][iou_index][idx]:
                continue
            image, p = provenance[identifier - 1]
            target = int(er["dtMatches"][iou_index][idx])
            if target:
                matched[(image, target)] = p
            evaluated.append((image, p, target))
    return matched, evaluated


def summarize(rows, annotations):
    result = {}
    for branch in ("baseline", "candidate"):
        all_matches, emitted = official_matches(rows, annotations, branch, False)
        shown_matches, _ = official_matches(rows, annotations, branch, True)
        lost = all_matches.keys() - shown_matches.keys()
        recovered = shown_matches.keys() - all_matches.keys()
        hidden_match = [
            (image, p, target) for image, p, target in emitted if target and not default_visible(p)
        ]
        hidden_fp = [
            (image, p, target)
            for image, p, target in emitted
            if not target and not default_visible(p)
        ]
        lost_hidden = [
            (image, p, target) for image, p, target in hidden_match if (image, target) in lost
        ]

        def reasons(items):
            c = Counter(x for _, p, _ in items for x in decisions(p))
            return dict(c.most_common())

        by_category = Counter(p["category"] for _, p, _ in lost_hidden)
        by_evidence = defaultdict(lambda: {"lost_matched": 0, "hidden_false_positive": 0})
        for rows_, k in ((lost_hidden, "lost_matched"), (hidden_fp, "hidden_false_positive")):
            for _, p, _ in rows_:
                by_evidence[p.get("evidence_level", "legacy")][k] += 1
        result[branch] = {
            "all_matched_targets": len(all_matches),
            "visible_matched_targets": len(shown_matches),
            "all_matched_but_not_visible_targets": len(lost),
            "visible_only_matches_due_to_matching_order": len(recovered),
            "lost_target_with_hidden_matched_box": len(lost_hidden),
            "lost_target_hidden_reasons_nonexclusive": reasons(lost_hidden),
            "all_hidden_matched_boxes": len(hidden_match),
            "all_hidden_matched_reasons_nonexclusive": reasons(hidden_match),
            "hidden_unmatched_boxes": len(hidden_fp),
            "hidden_unmatched_reasons_nonexclusive": reasons(hidden_fp),
            "lost_target_categories": dict(by_category.most_common()),
            "hidden_evidence_status_counts": dict(by_evidence),
            "conservative_note": "Reasons are nonexclusive and descriptive; a target visible only due to different matching order is not a new inference. No operating rule selected from these observations.",
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = {
        "scope": "Post-hoc descriptive hidden target matching; no threshold tuning",
        **{
            split: summarize(
                json.loads((args.archive / f"{split}-rows.json").read_text()),
                args.archive / "annotations.json",
            )
            for split in ("validation", "test")
        },
    }
    write_json(args.output, result)


if __name__ == "__main__":
    main()
