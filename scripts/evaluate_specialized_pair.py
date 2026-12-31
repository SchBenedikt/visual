"""Actual shared-stage paired evaluation of closed-source invariant and broad quality.

Only trusted local public benchmark inputs; the baseline is ACTUAL localized
RT-DETR/DINO/Florence output captured before source specialization. It is not a
reconstructed old result or a separate production API. Independent metrics use
identical official mappings and selected source bytes.
"""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from scripts.evaluate_official import coco_eval, coco_mapping, mapped_detections, runtime_provenance
from scripts.evaluate_real_events import selected_match
from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.media import image_rgb
from visual_core.source_specialization import CLOSED_IDS


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(rows, closed_only=True):
    return [
        (r["category"], r["score"], r["box"], r.get("model"), r.get("revision"))
        for r in rows
        if r.get("kind") == "object"
        and r.get("box")
        and (not closed_only or r["category"] in CLOSED_IDS)
    ]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def evaluate_coco(args, engine, data):
    image_map = {x["id"]: x for x in data["images"]}
    ids = sorted(image_map)
    mapping = coco_mapping(data["categories"])
    baseline = []
    candidate = []
    timing = []
    before = runtime_provenance(args.models, args.threads)
    expected_images = {}
    if args.selection:
        selection = json.loads(args.selection.read_text())
        if selection.get("image_ids") != ids or selection.get("subset_annotation_sha256") != digest(
            args.annotations
        ):
            raise ValueError("Frozen selected IDs/annotation bytes mismatch")
        mapping_path = args.annotations.parent / "mapping.json"
        if (
            digest(mapping_path) != selection.get("mapping_sha256")
            or json.loads(mapping_path.read_text()) != mapping
        ):
            raise ValueError("Frozen exact category mapping mismatch")
        expected_images = {item["image_id"]: item for item in selection["images"]}
        if set(expected_images) != set(ids):
            raise ValueError("Frozen image manifest mismatch")
    for id_ in ids:
        spec = image_map[id_]
        name = spec["file_name"]
        path = args.images / name
        if Path(name).name != name:
            raise ValueError("Unexpected image filename")
        sha = digest(path)
        if expected_images and (
            expected_images[id_]["sha256"] != sha or expected_images[id_]["file"] != name
        ):
            raise ValueError("Frozen image bytes mismatch")
        with Image.open(path) as src:
            image = src.convert("RGB")
        if image.size != (spec["width"], spec["height"]):
            raise ValueError("Unexpected dimensions")
        b, c, detail, elapsed = engine.evaluate_paired_image(
            image, Options(source_specialization=True)
        )
        if signature(b) != signature(c):
            raise RuntimeError("Closed baseline invariant failed")
        timing.append(
            {
                "image_id": id_,
                "seconds": elapsed,
                "extra_stage_seconds": detail["source_specialization"]["extra_stage_seconds"],
                "detector_passes": detail["detector_passes"],
            }
        )
        baseline.append({"image_id": id_, "image_sha256": sha, "predictions": b})
        candidate.append(
            {
                "image_id": id_,
                "image_sha256": sha,
                "predictions": c,
                "source_specialization": detail["source_specialization"],
            }
        )
        partial = {
            "baseline_records": baseline,
            "candidate_records": candidate,
            "timings": timing,
            "complete": False,
            "mapping": mapping,
            "annotation_sha256": digest(args.annotations),
        }
        write(args.output.with_suffix(".partial.json"), partial)
        print(
            f"{len(baseline)}/{len(ids)} {id_}: {elapsed:.2f}s closed={len(signature(b))}",
            flush=True,
        )

    def evaluate(records):
        det, unmapped = mapped_detections(records, image_map, mapping)
        with contextlib.redirect_stdout(io.StringIO()):
            fixed = coco_eval(args.annotations, det, ids, 0.5)
            emitted = coco_eval(args.annotations, det, ids, 0.0)
        return {
            "mapped_detection_count": len(det),
            "unmapped_prediction_counts": unmapped,
            **fixed,
            "all_emitted": emitted["fixed_score"],
        }

    after = runtime_provenance(args.models, args.threads)
    if any(before[k] != after[k] for k in ("engine_sha256", "model_manifests")):
        raise RuntimeError("Engine or model manifests changed during inference")
    result = {
        "protocol": "Actual shared-stage independent paired inference. Strict closed baseline localized rows preserved exactly; no novel closed. Extra stage seconds measured inside shared pass, not isolated baseline latency.",
        "complete": True,
        "image_ids": ids,
        "annotation_sha256": digest(args.annotations),
        "mapping": mapping,
        "baseline": evaluate(baseline),
        "candidate": evaluate(candidate),
        "baseline_records": baseline,
        "candidate_records": candidate,
        "timings": timing,
        "provenance": after,
        "selection_sha256": digest(args.selection) if args.selection else None,
    }
    write(args.output, result)


def evaluate_events(args, engine, data):
    before = runtime_provenance(args.models, args.threads)
    baseline = {}
    candidate = {}
    timing = {}
    for spec in data["images"]:
        path = args.images / spec["file"]
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError("Public photo hash changed")
        image = image_rgb(raw, engine.settings.max_pixels)
        if list(image.size) != spec["original_size"]:
            raise ValueError("Photo dimensions changed")
        b, c, detail, elapsed = engine.evaluate_paired_image(
            image,
            Options(
                source_specialization=True, detect_people=False, extended_vocabulary="required"
            ),
        )
        if signature(b) != signature(c):
            raise RuntimeError("Closed baseline invariant failed")
        timing[spec["file"]] = {
            "seconds": elapsed,
            "extra_stage_seconds": detail["source_specialization"]["extra_stage_seconds"],
            "detector_passes": detail["detector_passes"],
        }

        def record(rows):
            return {
                "source": spec,
                "localized_candidates": sum(bool(r.get("box")) for r in rows),
                "selected_match": selected_match(rows, spec),
                "predictions": rows,
            }

        baseline[spec["file"]] = record(b)
        candidate[spec["file"]] = record(c)
        candidate[spec["file"]]["source_specialization"] = detail["source_specialization"]
        for name, records in [("baseline", baseline), ("candidate", candidate)]:
            write(
                args.output.with_name(args.output.stem + "-" + name + ".json"),
                {
                    "protocol": "Actual paired shared-stage localized output, fixed selected real-event target boxes, not exhaustive precision or AP.",
                    "results": records,
                    "timings": timing,
                    "provenance": runtime_provenance(args.models, args.threads),
                },
            )
        print(
            spec["file"],
            round(elapsed, 2),
            baseline[spec["file"]]["selected_match"]["matched"],
            candidate[spec["file"]]["selected_match"]["matched"],
            flush=True,
        )
    after = runtime_provenance(args.models, args.threads)
    if any(before[k] != after[k] for k in ("engine_sha256", "model_manifests")):
        raise RuntimeError("Engine or model manifests changed during inference")
    write(
        args.output,
        {
            "complete": True,
            "annotation_sha256": digest(args.annotations),
            "baseline": baseline,
            "candidate": candidate,
            "timings": timing,
            "provenance": after,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--selection", type=Path)
    p.add_argument("--events", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    engine = Engine(
        Settings(models=args.models, device="cpu", threads=args.threads, tokens={"eval": "x" * 32})
    )
    data = json.loads(args.annotations.read_text())
    if args.events:
        evaluate_events(args, engine, data)
    else:
        evaluate_coco(args, engine, data)


if __name__ == "__main__":
    main()
