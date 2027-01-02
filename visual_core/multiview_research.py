"""Private integration experiment for the frozen proposal-admission head.

Not selected by service/worker/API options. Keep native scores and evidence
semantics unchanged. The frozen research head is local and checksum-pinned.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from .engine import QUALITY, Engine
from .source_specialization import COCO_NAMES
from .taxonomy import object_id
from .tiling import area, fuse, overlap, remap, tile_grid

HEAD_SHA256 = "d792624800b0d135fdf89b4234142b08ac474decb41613312d936a3ee6fdeb14"
CLASS_INDEX = {object_id(name): i for i, name in enumerate(COCO_NAMES)}
FLOOR = 0.30
FINE_SIDE = 224
FINE_BUDGET = 6
WEIGHT = 0.50
ADMISSION_THRESHOLD = 0.45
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


def box_iou(a, b):
    common = overlap(a, b)
    return common / (area(a) + area(b) - common)


def logit(score):
    score = np.clip(score, 1e-5, 1 - 1e-5)
    return np.log(score / (1 - score))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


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


def load_head(path: Path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HEAD_SHA256:
        raise ValueError("This research integration only accepts the frozen admission head")
    head = {k: np.asarray(v, dtype=float) for k, v in json.loads(raw).items()}
    width = len(FEATURES) + len(COCO_NAMES)
    if (
        set(head) != {"mu", "scale", "coef"}
        or head["mu"].shape != (width,)
        or head["scale"].shape != (width,)
        or head["coef"].shape != (width + 1,)
        or not all(np.isfinite(v).all() for v in head.values())
        or (head["scale"] <= 0).any()
    ):
        raise ValueError("Invalid admission head")
    return head


def admitted(pool, raw, head):
    if not pool:
        return []
    x = features(pool, raw)
    learned = (x - head["mu"]) / head["scale"] @ head["coef"][:-1] + head["coef"][-1]
    native = np.array([r["score"] for r in pool])
    ranks = sigmoid((1 - WEIGHT) * logit(native) + WEIGHT * learned)
    return [
        dict(
            row,
            admission_rank=float(rank),
            admission_method="frozen_multiview_logit_blend",
            admission_head_sha256=HEAD_SHA256,
        )
        for row, rank in zip(pool, ranks, strict=True)
        if rank >= ADMISSION_THRESHOLD
    ]


class IntegratedMultiviewResearchEngine(Engine):
    """Use actual production downstream stages for a private paired evaluation.

    This class is never constructed by the production service. Unsupported
    settings use the unchanged base path; no public mode or API option exists.
    """

    def __init__(self, settings, head_path):
        super().__init__(settings)
        self.admission_head = load_head(head_path)

    def _primary_detections(self, image, options, report_pass=None):
        if (
            options.detector != "detector"
            or options.tiling != "auto"
            or options.tile_size is not None
            or options.tile_budget is not None
            or options.tile_overlap != 0.20
            or options.object_threshold is not None
            or not options.detect_people
        ):
            return super()._primary_detections(image, options, report_pass)
        raw = [dict(r, source="global") for r in self._detect(image, FLOOR)]
        # Keep precisely the existing .45 planning and person-accessory hints.
        original_global = [r for r in raw if r["score"] >= QUALITY["object"]]
        people = [r["box"] for r in original_global if r["category"] == "object.other.person"]
        small = not original_global or any(
            r["uncertain"] or area(r["box"]) < 0.01 for r in original_global
        )
        side = max(image.size)
        uniform = (
            tile_grid(*image.size, 384, 0.2, 9 if small else 4)
            if (side >= 900 or (side >= 480 and small))
            else []
        )
        fine = tile_grid(*image.size, FINE_SIDE, 0.25, FINE_BUDGET) if side >= 480 else []
        fine = [tile for tile in fine if tile not in uniform]
        passes = 1
        if report_pass:
            report_pass(passes)
        for source, tiles in (("uniform", uniform), ("fine", fine)):
            for tile in tiles:
                with image.crop(tile.bounds()) as crop:
                    raw.extend(
                        dict(remap(r, tile, *image.size), source=source)
                        for r in self._detect(crop, FLOOR)
                    )
                passes += 1
                if report_pass:
                    report_pass(passes)
        pool = fuse(raw) if uniform or fine else raw
        # All final score and uncertainty fields retain native detector semantics.
        rows = admitted(pool, raw, self.admission_head)
        return (
            rows,
            people,
            {
                "global_detections": len(original_global),
                "pre_merge": len(raw),
                "tiles": [tile.normalized(*image.size) for tile in (*uniform, *fine)],
                "passes": passes,
                "admission": {
                    "status": "research_only",
                    "head_sha256": HEAD_SHA256,
                    "pool": len(pool),
                    "selected": len(rows),
                    "rank_threshold": ADMISSION_THRESHOLD,
                    "native_score_unchanged": True,
                },
            },
        )
