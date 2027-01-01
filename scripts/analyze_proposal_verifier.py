"""Paired, image-group uncertainty analysis of a frozen proposal verifier trial."""

import argparse
import contextlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.evaluate_official import coco_mapping, mapped_detections
from scripts.evaluate_quality import box_iou
from scripts.evaluate_region_probe_detector import ANNOTATION_SHA
from scripts.train_region_probe import digest, write_json


def counts(annotations, records, threshold):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    data = json.loads(annotations.read_text())
    mapping = coco_mapping(data["categories"])
    det, unmapped = mapped_detections(records, {r["image_id"]: r for r in records}, mapping)
    if unmapped:
        raise ValueError(f"Unmapped categories: {unmapped}")
    image_ids = [r["image_id"] for r in records]
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Duplicate evaluation image")
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotations))
        dt = gt.loadRes(det)
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
    by_image = {i: np.zeros(3, dtype=int) for i in image_ids}
    by_class = defaultdict(lambda: np.zeros(3, dtype=int))
    rank_scores, rank_matches = [], []
    iou_index = next(i for i, t in enumerate(evaluator.params.iouThrs) if np.isclose(t, 0.5))
    for er in evaluator.evalImgs:
        if er is None or list(er["aRng"]) != list(evaluator.params.areaRng[0]):
            continue
        eligible = np.asarray(er["dtScores"]) >= threshold
        excluded = np.asarray(er["dtIgnore"])[iou_index].astype(bool)
        matched = np.asarray(er["dtMatches"])[iou_index] > 0
        rank_scores.extend(np.asarray(er["dtScores"])[~excluded].tolist())
        rank_matches.extend(matched[~excluded].tolist())
        tp = int(np.sum(eligible & ~excluded & matched))
        fp = int(np.sum(eligible & ~excluded & ~matched))
        fn = int(np.sum(~np.asarray(er["gtIgnore"]).astype(bool))) - tp
        by_image[er["image_id"]] += [tp, fp, fn]
        by_class[gt.cats[er["category_id"]]["name"]] += [tp, fp, fn]
    return by_image, by_class, reliability(rank_scores, rank_matches)


def reliability(scores, matches, bins=10):
    """Empirical score/match agreement, not a claim of calibrated probabilities."""
    s = np.asarray(scores, dtype=float)
    m = np.asarray(matches, dtype=float)
    if (
        s.shape != m.shape
        or not np.isfinite(s).all()
        or np.any((s < 0) | (s > 1))
        or not np.isin(m, [0, 1]).all()
        or bins < 1
    ):
        raise ValueError("Invalid score/match observations")
    assignment = np.minimum((s * bins).astype(int), bins - 1)
    rows = []
    ece = 0.0
    for i in range(bins):
        mask = assignment == i
        n = int(mask.sum())
        mean = float(s[mask].mean()) if n else None
        accuracy = float(m[mask].mean()) if n else None
        if n:
            ece += n * abs(mean - accuracy)
        rows.append(
            {
                "score_interval": [i / bins, (i + 1) / bins],
                "n": n,
                "mean_rank_score": mean,
                "matched_fraction": accuracy,
            }
        )
    return {
        "scope": "All nonignored same-pool candidates at official IoU .50; score/match diagnostics, not calibrated probabilities",
        "n": len(s),
        "ece": ece / len(s) if len(s) else None,
        "brier": float(np.mean((s - m) ** 2)) if len(s) else None,
        "bins": rows,
    }


def scores(counts):
    tp, fp, fn = np.moveaxis(np.asarray(counts, dtype=float), -1, 0)
    p = np.divide(tp, tp + fp, out=np.full_like(tp, np.nan), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.full_like(tp, np.nan), where=(tp + fn) > 0)
    f = np.divide(
        2 * tp, 2 * tp + fp + fn, out=np.full_like(tp, np.nan), where=(2 * tp + fp + fn) > 0
    )
    return np.stack((p, r, f), axis=-1)


def paired_bootstrap(baseline, candidate, samples=10000, seed=20270103):
    """Resample entire paired image groups, not correlated detection instances."""
    if set(baseline) != set(candidate) or not baseline or samples < 1:
        raise ValueError("Expected identical nonempty paired image groups")
    ids = sorted(baseline)
    b = np.asarray([baseline[i] for i in ids])
    c = np.asarray([candidate[i] for i in ids])
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(ids), size=(samples, len(ids)))
    draw = scores(c[idx].sum(axis=1)) - scores(b[idx].sum(axis=1))
    point = scores(c.sum(axis=0)) - scores(b.sum(axis=0))
    result = {}
    for k, name in enumerate(("precision", "recall", "f1")):
        finite = draw[np.isfinite(draw[:, k]), k]
        result[name] = {
            "delta": float(point[k]) if np.isfinite(point[k]) else None,
            "percentile_95": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
            "valid_resamples": len(finite),
        }
    return result


def maximum_matches(adjacency):
    """Maximum cardinality one-to-one bipartite matching, not greedy coverage."""
    owners = {}

    def augment(target, seen):
        for proposal in adjacency[target]:
            if proposal in seen:
                continue
            seen.add(proposal)
            if proposal not in owners or augment(owners[proposal], seen):
                owners[proposal] = target
                return True
        return False

    for target in range(len(adjacency)):
        augment(target, set())
    return len(owners)


def proposal_ceiling(annotations, records):
    """Oracle ceiling from fixed candidate geometry; labels are never changed."""
    data = json.loads(annotations.read_text())
    mapping = coco_mapping(data["categories"])
    groups = defaultdict(list)
    for ann in data["annotations"]:
        if not ann.get("iscrowd"):
            groups[ann["image_id"]].append(ann)
    total = geometric = class_aware = 0
    items = {}
    size_counts = {k: np.zeros(3, dtype=int) for k in ("small", "medium", "large")}
    for rec in records:
        w, h = rec["width"], rec["height"]
        proposals = rec["predictions"]
        targets = groups[rec["image_id"]]
        all_edges, class_edges = [], []
        for gt in targets:
            x, y, bw, bh = gt["bbox"]
            box = [x / w, y / h, (x + bw) / w, (y + bh) / h]
            eligible = [(i, box_iou(box, p["box"])) for i, p in enumerate(proposals)]
            ordered = [
                i for i, iou in sorted(eligible, key=lambda item: (-item[1], item[0])) if iou >= 0.5
            ]
            all_edges.append(ordered)
            class_edges.append(
                [i for i in ordered if mapping[proposals[i]["category"]] == gt["category_id"]]
            )
        g, c = maximum_matches(all_edges), maximum_matches(class_edges)
        n = len(targets)
        if not 0 <= c <= g <= n:
            raise ValueError("Invalid candidate geometry ceiling")
        items[str(rec["image_id"])] = {"gt": n, "geometric": g, "class_aware": c}
        for name, low, high in (
            ("small", 0, 32**2),
            ("medium", 32**2, 96**2),
            ("large", 96**2, float("inf")),
        ):
            selected = [i for i, gt in enumerate(targets) if low <= gt["area"] < high]
            # Independently match each stratum, a generous ceiling which ignores
            # competition for a proposal with objects in other size strata.
            size_counts[name] += [
                len(selected),
                maximum_matches([all_edges[i] for i in selected]),
                maximum_matches([class_edges[i] for i in selected]),
            ]
        total += n
        geometric += g
        class_aware += c
    return {
        "scope": "Ground-truth-assisted maximum cardinality matching at IoU .50 over the fixed proposal pool; generous diagnostic upper bound, not achieved inference or an official COCO score.",
        "gt": total,
        "geometric_matches": geometric,
        "class_aware_matches": class_aware,
        "geometric_recall_ceiling": geometric / total if total else None,
        "class_aware_recall_ceiling": class_aware / total if total else None,
        "images": items,
        "by_size": {
            name: {
                "gt": int(n),
                "geometric_matches": int(g),
                "class_aware_matches": int(c),
                "geometric_recall_ceiling": float(g / n) if n else None,
                "class_aware_recall_ceiling": float(c / n) if n else None,
            }
            for name, (n, g, c) in size_counts.items()
        },
        "size_scope": "Mask-area strata <32², 32²–<96², ≥96²; independent one-to-one oracle matching within each stratum, not additive across strata or official COCO AP.",
    }


def summarize_class(by_class_b, by_class_c):
    rows = {}
    for label in sorted(set(by_class_b) | set(by_class_c)):
        b, c = (np.asarray(d.get(label, [0, 0, 0])) for d in (by_class_b, by_class_c))
        if b[0] + b[2] != c[0] + c[2]:
            raise ValueError("Paired class ground truth differs")
        rows[label] = {
            "baseline": b.tolist(),
            "candidate": c.tolist(),
            "delta_tp": int(c[0] - b[0]),
            "delta_fp": int(c[1] - b[1]),
        }
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--trial", type=Path, required=True)
    args = p.parse_args()
    if digest(args.annotations) != ANNOTATION_SHA:
        raise ValueError("Unexpected official annotation revision")
    rows = json.loads((args.trial / "test-rows.json").read_text())
    report = json.loads((args.trial / "report.json").read_text())
    b, bc, br = counts(args.annotations, rows["baseline"], report["baseline_threshold"])
    c, cc, cr = counts(args.annotations, rows["candidate"], report["frozen"]["rule"]["threshold"])
    for key, by_image in [("baseline", b), ("candidate", c)]:
        expected = report["test"][key]["fixed_score"]["by_area"]["all"]
        if np.asarray(list(by_image.values())).sum(axis=0).tolist() != [
            expected[x] for x in ("tp", "fp", "fn")
        ]:
            raise ValueError("Official paired aggregation disagrees with reported benchmark")
    output = {
        "scope": "Paired percentile intervals on the fixed held-out image sample; not foundation-model independence or population-wide bounds.",
        "report_sha256": digest(args.trial / "report.json"),
        "resamples": 10000,
        "seed": 20270103,
        "count_order": ["tp", "fp", "fn"],
        "paired_intervals": paired_bootstrap(b, c),
        "images": {
            str(i): {"baseline": b[i].tolist(), "candidate": c[i].tolist()} for i in sorted(b)
        },
        "categories": summarize_class(bc, cc),
        "score_match_diagnostics": {"baseline": br, "candidate": cr},
        "proposal_pool_oracle": proposal_ceiling(args.annotations, rows["baseline"]),
    }
    write_json(args.trial / "paired-analysis.json", output)
    print(json.dumps(output["paired_intervals"], indent=2))


if __name__ == "__main__":
    main()
