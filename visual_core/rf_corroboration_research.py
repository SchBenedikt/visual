"""Private independent geometry corroboration of already-localized candidates.

No new boxes or score inflation; no face/identity embeddings. The actual
production service does not construct this experimental policy.
"""

import copy

import numpy as np

from .source_specialization import CLOSED_IDS
from .tiling import area, overlap

RF_SOURCE = "Roboflow/rf-detr-large"
RF_REVISION = "f62f7dd5252b61097cbace33886045816dadbde9"
FEATURES = (
    "native_score",
    "log_area",
    "log_aspect",
    "primary_internal_edge",
    "competing_label_flag",
    "same_class_RF_iou",
    "same_class_RF_score",
    "other_class_RF_iou",
    "other_class_RF_score",
    "crop_margin",
    "has_crop_margin",
    "person",
    "primary_global",
    "primary_tile",
)
MIN_IOU = 0.50
MIN_RF_SCORE = 0.40
RAW_CUTS = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
RANK_CUTS = (0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
DIRECT_RF_CUTS = (0.40, 0.50, 0.60, 0.70, 0.80, 0.90)


def box_iou(a, b):
    common = overlap(a, b)
    return common / max(area(a) + area(b) - common, 1e-12)


def eligible(row):
    from visual_web.visualization import default_visible

    return bool(
        row.get("kind") == "object"
        and row.get("box") is not None
        and row["category"] in CLOSED_IDS
        and row.get("score_type") == "detector_score"
        and not default_visible(row)
    )


def witnesses(row, rf):
    """Best actual same-category and other-category RF geometry; never invent labels."""
    same, other = [], []
    for r in rf:
        common = box_iou(row["box"], r["box"])
        (same if row["category"] == r["category"] else other).append(
            (common, r["score"], r)
        )

    def best(values):
        return max(values, key=lambda v: (v[0], v[1])) if values else (0.0, 0.0, None)

    return best(same), best(other)


def feature(row, rf):
    a = row["box"]
    width, height = a[2] - a[0], a[3] - a[1]
    same, other = witnesses(row, rf)
    crop = row.get("crop_evidence") or {}
    margin = crop.get("raw_similarity_margin")
    if margin is not None and not np.isfinite(margin):
        raise ValueError("Invalid crop evidence")
    return np.array(
        [
            row["score"],
            np.log(max(width * height, 1e-8)),
            np.log(width / height),
            float(row.get("edge_truncated", False)),
            float(bool(row.get("competing_labels"))),
            same[0],
            same[1],
            other[0],
            other[1],
            float(margin or 0.0),
            float(margin is not None),
            float(row["category"] == "object.other.person"),
            float(row.get("source") == "global"),
            float(row.get("source") == "tile"),
        ]
    )


def independent_support(row, rf, cutoff=MIN_RF_SCORE):
    """Conservative witness: exact mapped class, high enough overlap, no strong conflict."""
    same, other = witnesses(row, rf)
    margin = (row.get("crop_evidence") or {}).get("raw_similarity_margin")
    if (
        same[0] < MIN_IOU
        or same[1] < cutoff
        or row.get("edge_truncated")
        or row.get("competing_labels")
        or row.get("evidence_level") == "contradicted"
        or (margin is not None and margin <= -0.08)
        or (other[0] >= MIN_IOU and other[1] >= same[1])
    ):
        return None
    return {
        "model": RF_SOURCE,
        "revision": RF_REVISION,
        "box": same[2]["box"].copy(),
        "native_score": same[1],
        "iou": same[0],
    }


def promote(rows, rf, rule, head=None):
    """Only existing hidden boxes with qualifying independent corroboration are promoted."""
    result = copy.deepcopy(rows)
    for row in result:
        if not eligible(row):
            continue
        support = independent_support(
            row, rf, rule["threshold"] if rule["kind"] == "direct" else MIN_RF_SCORE
        )
        if support is None:
            continue
        rank = None
        if rule["kind"] == "learned":
            if head is None:
                raise ValueError("No fitted verifier")
            x = (feature(row, rf) - head["mu"]) / head["scale"]
            rank = float(
                1
                / (
                    1
                    + np.exp(
                        -np.clip(x @ head["coef"][:-1] + head["coef"][-1], -40, 40)
                    )
                )
            )
            if rank < rule["threshold"]:
                continue
        elif rule["kind"] != "direct":
            raise ValueError("Unknown corroboration rule")
        # Preserve native score, source, geometry and uncertainty. Distinguish
        # independent detector correspondence from an identity or calibrated claim.
        row["evidence_level"] = "cross_detector"
        row["supporting_models"] = list(
            dict.fromkeys([*row.get("supporting_models", [row["model"]]), RF_SOURCE])
        )
        row["experimental_rf_corroboration"] = {
            "witness": support,
            "rank": rank,
            "rank_type": "research_admission_not_calibrated_probability"
            if rank is not None
            else None,
        }
    return result
