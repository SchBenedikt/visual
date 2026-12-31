"""Bounded object geometry, semantic crop evidence and compact pixel-mask encoding.

All coordinates are normalized xyxy. Evidence labels are not calibrated probabilities.
"""

import math
import re

import numpy as np

from .taxonomy import CATEGORIES, object_id
from .tiling import area, overlap

REGION_LIMIT = 32
SEMANTIC_MARGIN = 0.015
MAX_MASK_PIXELS = 1024 * 1024
MAX_MASK_RUNS = 100_000


def valid_box(box):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def pixel_box(box, width, height):
    if not valid_box(box):
        raise ValueError("Invalid object box")
    return (
        math.floor(box[0] * width),
        math.floor(box[1] * height),
        math.ceil(box[2] * width),
        math.ceil(box[3] * height),
    )


def concept_labels(labels):
    """Strict bounded literal names only; generation may hallucinate. No commands or identity."""
    result = {}
    for value in labels[:32]:
        if not isinstance(value, str):
            continue
        label = " ".join(value.lower().split())
        if not re.fullmatch(r"[a-z][a-z -]{1,39}", label) or len(label.split()) > 3:
            continue
        if set(label.split()) & {
            "person",
            "people",
            "man",
            "woman",
            "face",
            "head",
            "child",
            "boy",
            "girl",
            "human",
            "adult",
            "portrait",
        }:
            continue
        matches = [
            k for k, item in CATEGORIES.items() if k.startswith("object.") and item["en"] == label
        ]
        key = matches[0] if matches else object_id(label)
        result.setdefault(key, label)
        if len(result) >= 12:
            break
    return result


def crop_indices(rows):
    # Audit ambiguous alternatives first. Never encode ordinary person boxes as region embeddings.
    candidates = [
        (i, r)
        for i, r in enumerate(rows)
        if r.get("kind") == "object"
        and valid_box(r.get("box"))
        and r["category"] != "object.other.person"
    ]
    # Reserve eight for strong detections so a crowd of weak candidates cannot
    # exhaust every embedding/verification slot. Audit competing labels next.
    strongest = sorted(candidates, key=lambda pair: pair[1]["score"], reverse=True)[:8]
    chosen = {i for i, _ in strongest}
    remaining = [pair for pair in candidates if pair[0] not in chosen]
    remaining.sort(
        key=lambda pair: (
            bool(pair[1].get("competing_labels")),
            bool(pair[1].get("uncertain")),
            pair[1]["score"],
        ),
        reverse=True,
    )
    return [i for i, _ in strongest + remaining[: REGION_LIMIT - len(strongest)]]


def geometric_relations(objects, limit=128):
    """Image-plane geometry only, not inferred physical/semantic relationships."""
    rows = [r for r in objects if valid_box(r.get("box"))][:REGION_LIMIT]
    out = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            if a.get("timestamp") != b.get("timestamp"):
                continue
            x, y = a["box"], b["box"]
            common = overlap(x, y)
            small = min(area(x), area(y))
            relation = None
            subject, object_ = a, b
            if common >= 0.95 * small and max(area(x), area(y)) > 1.4 * small:
                if area(x) > area(y):
                    subject, object_ = b, a
                relation = "inside_box"
            elif common >= 0.20 * small:
                relation = "overlaps_box"
            elif x[2] + 0.02 < y[0] or y[2] + 0.02 < x[0]:
                if y[2] < x[0]:
                    subject, object_ = b, a
                relation = "left_of"
            elif x[3] + 0.02 < y[1] or y[3] + 0.02 < x[1]:
                if y[3] < x[1]:
                    subject, object_ = b, a
                relation = "above"
            if relation:
                out.append(
                    {
                        "subject_seq": subject["seq"],
                        "predicate": relation,
                        "object_seq": object_["seq"],
                    }
                )
            if len(out) >= limit:
                return out
    return out


def encode_mask(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not 1 <= mask.size <= MAX_MASK_PIXELS:
        raise ValueError("Mask exceeds limits")
    flat = mask.reshape(-1)
    breaks = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], breaks, [flat.size]))).tolist()
    if flat[0]:
        counts.insert(0, 0)
    if len(counts) > MAX_MASK_RUNS:
        raise ValueError("Mask too complex for bounded storage")
    return {"width": mask.shape[1], "height": mask.shape[0], "counts": counts}


def decode_mask(value):
    width, height, counts = value["width"], value["height"], value["counts"]
    if (
        type(width) is not int
        or type(height) is not int
        or width < 1
        or height < 1
        or width * height > MAX_MASK_PIXELS
        or not isinstance(counts, list)
        or not 1 <= len(counts) <= MAX_MASK_RUNS
        or any(type(n) is not int or n < 0 for n in counts)
        or sum(counts) != width * height
    ):
        raise ValueError("Invalid mask encoding")
    return np.repeat(np.arange(len(counts)) % 2, counts).reshape(height, width).astype(bool)
