"""Re-evaluate archived real predictions with official COCO matching, no inference.

Only the minimal official bounding-annotation subset is redistributed under
COCO's annotation license; source images and trained model weights stay local.
"""

import argparse
import json
from pathlib import Path

from scripts.analyze_proposal_verifier import (
    counts,
    paired_bootstrap,
    proposal_ceiling,
    summarize_class,
)
from scripts.evaluate_official import coco_mapping
from scripts.evaluate_proposal_threshold_ablation import measure
from scripts.evaluate_region_probe_detector import ANNOTATION_SHA
from scripts.train_region_probe import digest, write_json

PREFIX = "proposal-verifier-"


def annotations_subset(data, image_ids):
    ids = set(image_ids)
    images = [
        {k: r[k] for k in ("id", "width", "height")} for r in data["images"] if r["id"] in ids
    ]
    if len(images) != len(ids) or set(r["id"] for r in images) != ids:
        raise ValueError("Missing actual held-out image metadata")
    annotations = [
        {k: r[k] for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")}
        for r in data["annotations"]
        if r["image_id"] in ids
    ]
    return {
        "info": {
            "description": "COCO val2017 actual proposal verifier held-out bounding annotations; no photographs"
        },
        "images": images,
        "categories": [{k: r[k] for k in ("id", "name")} for r in data["categories"]],
        "annotations": annotations,
    }


def prepare(source, archive, selection):
    if digest(source) != ANNOTATION_SHA:
        raise ValueError("Unverified full annotation source")
    ids = [r["image_id"] for r in selection["splits"]["test"]]
    subset = annotations_subset(json.loads(source.read_text()), ids)
    path = archive / (PREFIX + "annotations.json")
    write_json(path, subset)
    write_json(
        archive / (PREFIX + "annotations-reference.json"),
        {
            "source_annotations_sha256": ANNOTATION_SHA,
            "subset_sha256": digest(path),
            "image_ids": ids,
            "annotation_count": len(subset["annotations"]),
            "category_count": len(subset["categories"]),
        },
    )


def replay(archive):
    def load(name):
        return json.loads((archive / (PREFIX + name)).read_text())

    selection = load("selection.json")
    report = load("report.json")
    paired = load("paired-analysis.json")
    reference = load("annotations-reference.json")
    path = archive / (PREFIX + "annotations.json")
    if (
        digest(archive / (PREFIX + "selection.json")) != report["frozen"]["selection_sha256"]
        or digest(archive / (PREFIX + "report.json")) != paired["report_sha256"]
        or reference["source_annotations_sha256"] != ANNOTATION_SHA
        or reference["subset_sha256"] != digest(path)
    ):
        raise ValueError("Archived provenance/hash mismatch")
    ids = [r["image_id"] for r in selection["splits"]["test"]]
    data = json.loads(path.read_text())
    if (
        reference["image_ids"] != ids
        or set(ids) != {r["id"] for r in data["images"]}
        or len(data["annotations"]) != reference["annotation_count"]
        or len(data["categories"]) != reference["category_count"]
    ):
        raise ValueError("Archived annotation subset mismatch")
    rows = load("test-rows.json")
    mapping = coco_mapping(data["categories"])
    baseline_threshold = report["baseline_threshold"]
    candidate_threshold = report["frozen"]["rule"]["threshold"]
    checks = {}
    for key, threshold in [("baseline", baseline_threshold), ("candidate", candidate_threshold)]:
        if [r["image_id"] for r in rows[key]] != ids:
            raise ValueError("Archived prediction image IDs mismatch")
        result = measure(rows[key], path, mapping, threshold)
        expected = report["test"][key]
        if (
            result["metrics"] != expected["metrics"]
            or result["fixed_score"] != expected["fixed_score"]
        ):
            raise ValueError(f"Official metric replay mismatch: {key}")
        checks[key] = result["fixed_score"]["by_area"]["all"]
    control_path = archive / (PREFIX + "threshold-control.json")
    if control_path.is_file():
        control = json.loads(control_path.read_text())
        result = measure(rows["baseline"], path, mapping, control["threshold"])
        expected = control["test"]["selected"]
        if (
            result["metrics"] != expected["metrics"]
            or result["fixed_score"] != expected["fixed_score"]
        ):
            raise ValueError("Raw threshold control replay mismatch")
        checks["raw_threshold_control"] = result["fixed_score"]["by_area"]["all"]
    b, bc, br = counts(path, rows["baseline"], baseline_threshold)
    c, cc, cr = counts(path, rows["candidate"], candidate_threshold)
    expected_images = {
        str(i): {"baseline": b[i].tolist(), "candidate": c[i].tolist()} for i in sorted(b)
    }
    if (
        expected_images != paired["images"]
        or summarize_class(bc, cc) != paired["categories"]
        or paired_bootstrap(b, c) != paired["paired_intervals"]
        or {"baseline": br, "candidate": cr} != paired["score_match_diagnostics"]
        or proposal_ceiling(path, rows["baseline"]) != paired["proposal_pool_oracle"]
    ):
        raise ValueError("Paired counts/intervals/score diagnostics replay mismatch")
    return {
        "verified_images": len(ids),
        "verified_annotations": len(data["annotations"]),
        "official_metrics_replayed": checks,
        "paired_diagnostics_replayed": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("docs/benchmarks"))
    p.add_argument(
        "--prepare-from",
        type=Path,
        help="Prepare the licensed minimal subset from the exact official full annotations",
    )
    args = p.parse_args()
    if args.prepare_from:
        prepare(
            args.prepare_from,
            args.archive,
            json.loads((args.archive / (PREFIX + "selection.json")).read_text()),
        )
    print(json.dumps(replay(args.archive), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
