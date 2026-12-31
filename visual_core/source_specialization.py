"""Bounded native OWLv2 alternative branch and strict source specialization.

The closed COCO baseline is preserved exactly. Broad localized proposals come
from the independent joint-vocabulary branch; unselected source proposals are
explicitly diagnostics, never fabricated negative labels or hidden UI filtering.
"""

import math

import numpy as np

from .model_registry import MODELS
from .object_intelligence import valid_box
from .taxonomy import object_id
from .tiling import Tile, area, fuse, remap, tile_grid
from .vocabulary import DISCOVERY, GROUPS

COCO_NAMES = "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush".split(
    "|"
)
CLOSED_IDS = frozenset(object_id(name) for name in COCO_NAMES)
assert len(CLOSED_IDS) == 80
OWL_CLASS_THRESHOLD = 0.15
OWL_OBJECTNESS_THRESHOLD = 0.20
MAX_OWL_QUERIES = 180
MAX_OWL_PASSES = 4
MAX_DIAGNOSTICS = 512


def owl_labels(dynamic):
    """Fixed shared competition over the existing ontology; input-conditioned concepts only."""
    labels = {object_id(name): name for name in COCO_NAMES}
    for _, group in GROUPS:
        for category, aliases in group.items():
            labels.setdefault(category, aliases[0])
    for item in (dynamic or [])[:8]:
        category = item["category"]
        if category in DISCOVERY:
            labels.setdefault(category, DISCOVERY[category][0])
    if len(labels) > MAX_OWL_QUERIES:
        raise RuntimeError("Bounded OWLv2 vocabulary exceeded")
    return labels


def owl_detect(engine, image, labels):
    torch = engine._runtime()
    model, processor = engine._model("open_vocabulary_owl")
    keys = list(labels)
    phrases = ["a photo of " + labels[k] for k in keys]
    inputs = processor(images=image, text=[phrases], return_tensors="pt")
    with torch.inference_mode():
        output = model(**{k: v.to(engine.device) for k, v in inputs.items()})
    scores, indices = output.logits[0].sigmoid().max(-1)
    objectness = output.objectness_logits[0].sigmoid().reshape(-1)
    if objectness.numel() != scores.numel():
        raise RuntimeError("Invalid OWLv2 objectness shape")
    result = processor.post_process_grounded_object_detection(
        output,
        target_sizes=[(image.height, image.width)],
        threshold=OWL_CLASS_THRESHOLD,
        text_labels=[phrases],
    )[0]
    selected = (scores > OWL_CLASS_THRESHOLD).nonzero().reshape(-1).cpu().tolist()
    if len(selected) != len(result["scores"]):
        raise RuntimeError("Unexpected OWLv2 postprocessor mapping")
    # Native processor uses strict > and preserves patch order. Verify score
    # and label identity before attaching the independent raw objectness value.
    if any(
        abs(float(scores[i]) - float(s)) > 1e-5 or int(indices[i]) != int(label)
        for i, s, label in zip(selected, result["scores"], result["labels"])
    ):
        raise RuntimeError("OWLv2 postprocessor order mismatch")
    rows = []
    repo, revision = MODELS["open_vocabulary_owl"]
    for index, score, label, box in zip(
        selected, result["scores"], result["labels"], result["boxes"]
    ):
        raw_score = float(score)
        raw_objectness = float(objectness[index])
        category = keys[int(label)]
        coords = np.clip(
            box.cpu().numpy() / [image.width, image.height, image.width, image.height], 0, 1
        ).tolist()
        if (
            not math.isfinite(raw_score)
            or not math.isfinite(raw_objectness)
            or raw_objectness < OWL_OBJECTNESS_THRESHOLD
            or not valid_box(coords)
        ):
            continue
        rows.append(
            {
                "kind": "object",
                "category": category,
                "label": labels[category],
                "box": coords,
                "score": raw_score,
                "objectness_raw": raw_objectness,
                "uncertain": True,
                "score_type": "owlv2_raw_score",
                "source": "open_vocabulary",
                "model": repo,
                "revision": revision,
            }
        )
    return fuse(rows)


def detect_owl_extended(engine, image, options, dynamic=None, people_regions=(), report_pass=None):
    """Independent broad branch with the exact bounded development procedure."""
    labels = owl_labels(dynamic)
    budget = min(MAX_OWL_PASSES, options.extended_budget or 12)
    meta = {
        "model": MODELS["open_vocabulary_owl"][0],
        "revision": MODELS["open_vocabulary_owl"][1],
        "threshold": OWL_CLASS_THRESHOLD,
        "objectness_threshold": OWL_OBJECTNESS_THRESHOLD,
        "budget": budget,
        "passes": 0,
        "groups": [],
        "status": "applied",
        "query_count": len(labels),
    }
    rows = []

    def run(img, name, group, tile=None):
        if meta["passes"] >= budget:
            return
        meta["passes"] += 1
        meta["groups"].append(name)
        for row in owl_detect(engine, img, group):
            if not options.detect_people and row["category"] == "object.other.person":
                continue
            if row["category"] == "object.art.painting" and area(row["box"]) > 0.9:
                continue
            if tile:
                row = remap(row, tile, *image.size)
                row["source"] = "open_vocabulary_tile"
            rows.append(row)
        if report_pass:
            report_pass(meta["passes"])

    run(image, "joint_closed_and_curated", labels)
    if max(image.size) >= 800 and options.tiling != "off":
        for tile in tile_grid(*image.size, 512, options.tile_overlap, 2):
            with image.crop(tile.bounds()) as crop:
                run(crop, "joint_tile", labels, tile)
    if people_regions and options.tiling != "off":
        box = max(people_regions, key=area)
        if area(box) >= 0.02:
            x1, y1, x2, y2 = box
            w, h = image.size
            padx = max(0.035, (x2 - x1) * 0.15)
            pady = max(0.035, (y2 - y1) * 0.12)
            tile = Tile(
                max(0, int((x1 - padx) * w)),
                max(0, int((y1 - pady) * h)),
                min(w, int((x2 + padx) * w)),
                min(h, int((y1 + (y2 - y1) * 0.52 + pady) * h)),
            )
            if tile.right - tile.left >= 128 and tile.bottom - tile.top >= 128:
                focused = {
                    k: v
                    for k, v in labels.items()
                    if k.endswith(
                        (
                            ".headphones",
                            ".sunglasses",
                            ".eyeglasses",
                            ".hat",
                            ".earrings",
                            ".necklace",
                        )
                    )
                }
                with image.crop(tile.bounds()) as crop:
                    run(crop, "accessories_focus", focused, tile)
    meta["detections"] = len(rows)
    return rows, meta


def closed(row):
    return (
        row.get("kind") == "object"
        and row.get("category") in CLOSED_IDS
        and valid_box(row.get("box"))
    )


def custom(row):
    return str(row.get("category", "")).startswith("object.custom.")


def row_key(row):
    return (
        row.get("category"),
        row.get("model"),
        row.get("revision"),
        row.get("score"),
        tuple(row.get("box") or []),
    )


def specialize(baseline, alternative, baseline_vectors, alternative_vectors):
    """Strict DEV-selected architecture, no unsupported novel closed rows.

    Return original row objects in stable order, remapping actual crop vectors
    to their final prediction index. No fusion or score comparisons across the
    final closed/open boundary: closed baseline geometry and ranking invariant.
    """
    chosen = [(0, i) for i, r in enumerate(baseline) if closed(r) or custom(r)]
    chosen += [
        (1, i)
        for i, r in enumerate(alternative)
        if r.get("kind") == "object"
        and r.get("category") not in CLOSED_IDS
        and valid_box(r.get("box"))
        and not custom(r)
    ]
    branches = (baseline, alternative)
    vecs = (dict(baseline_vectors), dict(alternative_vectors))
    rows = [branches[s][i] for s, i in chosen]
    vectors = [(j, vecs[s][i]) for j, (s, i) in enumerate(chosen) if i in vecs[s]]
    selected = set(chosen)
    emitted = {row_key(r) for r in rows}
    diagnostics = []
    omitted = 0
    for source, branch in enumerate(branches):
        for i, row in enumerate(branch):
            if (source, i) in selected or not valid_box(row.get("box")) or row_key(row) in emitted:
                continue
            if not isinstance(row.get("score"), (int, float)) or not math.isfinite(row["score"]):
                continue
            omitted += 1
            if len(diagnostics) >= MAX_DIAGNOSTICS:
                continue
            item = {
                k: row[k]
                for k in (
                    "category",
                    "box",
                    "score",
                    "score_type",
                    "model",
                    "revision",
                    "objectness_raw",
                    "evidence_level",
                    "uncertain",
                )
                if k in row
            }
            item["reason"] = (
                "alternate_broad_baseline" if source == 0 else "closed_alternative_not_emitted"
            )
            diagnostics.append(item)
    detail = {
        "status": "applied",
        "closed_baseline_count": sum(closed(r) for r in rows),
        "broad_alternative_count": sum(s == 1 for s, i in chosen),
        "novel_closed_enabled": False,
        "alternate_proposal_count": omitted,
        "alternate_proposals_truncated": omitted > len(diagnostics),
        "alternate_proposals": diagnostics,
        "indexed_crop_vectors": len(vectors),
    }
    return rows, vectors, detail
