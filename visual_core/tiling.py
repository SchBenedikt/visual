"""Bounded deterministic whole-image slicing and class-aware duplicate suppression."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    left: int
    top: int
    right: int
    bottom: int

    def bounds(self):
        return self.left, self.top, self.right, self.bottom

    def normalized(self, width, height):
        return [self.left / width, self.top / height, self.right / width, self.bottom / height]


def tile_grid(width: int, height: int, size: int, overlap: float, budget: int) -> list[Tile]:
    """Enlarge crops if necessary to cover every pixel within the pass budget."""
    if width <= 0 or height <= 0 or size < 128 or not 0 <= overlap <= 0.5 or not 1 <= budget <= 16:
        raise ValueError("Invalid tile geometry/budget")
    ideal_cols = max(1, math.ceil((width / size - overlap) / (1 - overlap)))
    ideal_rows = max(1, math.ceil((height / size - overlap) / (1 - overlap)))

    def extent(length, count):
        return min(length, math.ceil(length / (count - (count - 1) * overlap)))

    def loss(shape):
        c, r = shape
        w, h = extent(width, c), extent(height, r)
        return (max(w / size, h / size), abs(math.log(w / h)), -c * r, c, r)

    cols, rows = min(
        (
            (c, r)
            for c in range(1, min(ideal_cols, budget) + 1)
            for r in range(1, min(ideal_rows, budget // c) + 1)
        ),
        key=loss,
    )
    if cols == rows == 1:
        return []
    crop_width, crop_height = extent(width, cols), extent(height, rows)

    def starts(length, crop, count):
        return (
            [round(i * (length - crop) / (count - 1)) for i in range(count)] if count > 1 else [0]
        )

    return [
        Tile(x, y, x + crop_width, y + crop_height)
        for y in starts(height, crop_height, rows)
        for x in starts(width, crop_width, cols)
    ]


def remap(row, tile: Tile, width, height):
    x1, y1, x2, y2 = row["box"]
    cw, ch = tile.right - tile.left, tile.bottom - tile.top
    box = [
        (tile.left + x1 * cw) / width,
        (tile.top + y1 * ch) / height,
        (tile.left + x2 * cw) / width,
        (tile.top + y2 * ch) / height,
    ]
    clipped = (
        (x1 <= 0.015 and tile.left > 0)
        or (y1 <= 0.015 and tile.top > 0)
        or (x2 >= 0.985 and tile.right < width)
        or (y2 >= 0.985 and tile.bottom < height)
    )
    return dict(
        row,
        box=box,
        source="tile",
        tile=tile.normalized(width, height),
        edge_truncated=clipped,
        uncertain=row["uncertain"] or clipped,
    )


def area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def overlap(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def fuse(rows, iou_threshold=0.5):
    """Class-aware NMS and suppression of internal crop-edge fragments.

    Scores are not averaged or treated as independent calibrated evidence.
    """
    out = []
    for row in sorted(
        rows,
        key=lambda x: (
            not x.get("edge_truncated", False),
            x.get("score_type") == "detector_score",
            x["score"],
        ),
        reverse=True,
    ):
        candidate = None
        a = row["box"]
        for kept in out:
            if row["category"] != kept["category"]:
                continue
            b = kept["box"]
            intersect = overlap(a, b)
            union = area(a) + area(b) - intersect
            if (union > 0 and intersect / union >= iou_threshold) or (
                row.get("edge_truncated", False) and area(a) > 0 and intersect / area(a) >= 0.8
            ):
                candidate = kept
                break
        if candidate is None:
            out.append(
                dict(
                    row,
                    sources=list(row.get("sources", [row.get("source", "global")])),
                    supporting_models=list(
                        row.get("supporting_models", [row["model"]] if row.get("model") else [])
                    ),
                )
            )
        else:
            for model in row.get("supporting_models", [row["model"]] if row.get("model") else []):
                if model not in candidate["supporting_models"]:
                    candidate["supporting_models"].append(model)
            for source in row.get("sources", [row.get("source", "global")]):
                if source not in candidate["sources"]:
                    candidate["sources"].append(source)
    return sorted(out, key=lambda x: x["score"], reverse=True)


# Narrow contradictory whole-object labels observed on the diagnostic image.
# Do not generalize this to arbitrary overlapping classes or part-whole pairs.
CONFLICTS = {
    ("object.animal.bird", "object.nature.insect"),
    ("object.vehicle.bicycle", "object.vehicle.tractor"),
}


def suppress_conflicts(rows):
    primary = [
        r
        for r in rows
        if r.get("score_type") == "detector_score"
        and r["score"] >= 0.85
        and not r.get("edge_truncated")
    ]
    output, rejected = [], []
    for row in rows:
        contradiction = False
        if row.get("score_type") == "open_vocabulary_raw_score":
            for known in primary:
                if (known["category"], row["category"]) not in CONFLICTS:
                    continue
                intersection = overlap(known["box"], row["box"])
                union = area(known["box"]) + area(row["box"]) - intersection
                if union and intersection / union >= 0.65:
                    rejected.append(
                        {
                            "category": row["category"],
                            "conflicts_with": known["category"],
                            "raw_score": row["score"],
                        }
                    )
                    contradiction = True
                    break
        if not contradiction:
            output.append(row)
    return output, rejected


# Explicitly confusable whole-object labels. We flag, rather than automatically
# remove, near-overlap alternatives. Different objects can genuinely overlap,
# and scores from two different prompts are not comparable probabilities.
COMPETING_LABELS = {
    ("object.animal.dog", "object.animal.cat"),
    ("object.vehicle.motorcycle", "object.vehicle.boat"),
    ("object.vehicle.motorcycle", "object.vehicle.tractor"),
    ("object.vehicle.scooter", "object.vehicle.boat"),
    ("object.vehicle.scooter", "object.vehicle.tractor"),
    ("object.structure.tower", "object.structure.lighthouse"),
    ("object.structure.building", "object.structure.lighthouse"),
    ("object.structure.canopy", "object.structure.bridge"),
    ("object.household.standing_fan", "object.electronics.audio_mixer"),
    ("object.household.standing_fan", "object.sports.basketball_hoop"),
}


def flag_competing_labels(rows):
    by_category = {}
    result = [dict(row) for row in rows]
    for row in result:
        if row.get("box"):
            by_category.setdefault(row["category"], []).append(row)
    for left, right in sorted(COMPETING_LABELS):
        for a in by_category.get(left, []):
            for b in by_category.get(right, []):
                common = overlap(a["box"], b["box"])
                smaller = min(area(a["box"]), area(b["box"]))
                union = area(a["box"]) + area(b["box"]) - common
                if union and smaller and common / union >= 0.45 and common / smaller >= 0.75:
                    for current, other in ((a, b), (b, a)):
                        alts = current.setdefault("competing_labels", [])
                        if len(alts) < 8 and not any(
                            x["category"] == other["category"] for x in alts
                        ):
                            alts.append(
                                {
                                    "category": other["category"],
                                    "raw_score": other["score"],
                                    "score_type": other.get("score_type"),
                                    "overlap_iou": common / union,
                                }
                            )
    return result
