"""Public real-photo selected-object diagnostic. Freeze annotations before inference."""

import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path
from urllib.request import Request, urlopen

from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.media import image_rgb


def iou(a, b):
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])

    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def selected_match(predictions, image):
    w, h = image["review_size"]
    choices = []
    for target_idx, target in enumerate(image["targets"]):
        box = [v / (w if i % 2 == 0 else h) for i, v in enumerate(target["box"])]
        for idx, p in enumerate(predictions):
            if p.get("box") and p["category"] in target["categories"]:
                choices.append((iou(box, p["box"]), target_idx, idx))
    matches = {}
    taken = set()
    for overlap, target_idx, idx in sorted(choices, reverse=True):
        if overlap >= 0.5 and target_idx not in matches and idx not in taken:
            matches[target_idx] = (overlap, idx)
            taken.add(idx)
    result = []
    for i, target in enumerate(image["targets"]):
        if i in matches:
            overlap, idx = matches[i]
            p = predictions[idx]
            result.append(
                {
                    "object": target["object"],
                    "matched": True,
                    "iou": overlap,
                    "category": p["category"],
                    "raw_score": p["score"],
                    "prediction_index": idx,
                }
            )
        else:
            best = max((x[0] for x in choices if x[1] == i), default=0.0)
            result.append(
                {"object": target["object"], "matched": False, "best_class_aware_iou": best}
            )
    return {"selected_targets": len(image["targets"]), "matched": len(matches), "targets": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations", type=Path, default=Path("docs/benchmarks/real-event-annotations.json")
    )
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--source-policy",
        choices=("auto", "baseline", "specialized"),
        default="auto",
        help="Research-only reproducible paired policy, not a user quality mode.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch exact public Wikimedia originals to the explicit local directory.",
    )
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text())
    args.images.mkdir(parents=True, exist_ok=True)
    for spec in annotations["images"]:
        path = args.images / spec["file"]
        if args.download and not path.exists():
            req = Request(
                spec["download"],
                headers={
                    "User-Agent": "VisualResearch/0.1 (https://github.com/SchBenedikt/visual)"
                },
            )
            with urlopen(req, timeout=60) as response, path.open("wb") as target:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
                raise RuntimeError("Original photograph changed; stop and review annotations")
    engine = Engine(
        Settings(models=args.models, device="cpu", threads=args.threads, tokens={"eval": "x" * 32})
    )
    results = {}
    for spec in annotations["images"]:
        img = image_rgb((args.images / spec["file"]).read_bytes(), engine.settings.max_pixels)
        if list(img.size) != spec["original_size"]:
            raise RuntimeError("Original dimensions do not match frozen annotations")
        started = time.perf_counter()
        predictions, _, _, detail = engine._analyze_image(
            img,
            Options(
                detect_people=False,
                extended_vocabulary="required",
                source_specialization=None
                if args.source_policy == "auto"
                else args.source_policy == "specialized",
            ),
        )
        elapsed = time.perf_counter() - started
        result = {
            "seconds": elapsed,
            "detector_passes": detail["detector_passes"],
            "localized_candidates": sum(bool(p.get("box")) for p in predictions),
            "peak_process_rss_native_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "detail": detail,
            "predictions": predictions,
            "selected_match": selected_match(predictions, spec),
            "supported_selected_match": selected_match(
                [
                    r
                    for r in predictions
                    if r.get("evidence_level") in {"cross_detector", "crop_supported"}
                ],
                spec,
            ),
        }
        results[spec["file"]] = result
        print(
            spec["file"],
            elapsed,
            result["localized_candidates"],
            result["selected_match"]["matched"],
            flush=True,
        )
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(
            json.dumps(
                {
                    "annotations": annotations,
                    "platform": platform.platform(),
                    "threads": args.threads,
                    "source_policy": args.source_policy,
                    "device": "cpu",
                    "options": "automatic, extended required, generic person output off",
                    "timing": "first image includes model loading; subsequent images warm; RSS process cumulative peak, native units",
                    "license_notice": "Source photographs retain the licenses and individual attribution recorded in annotations (CC BY-SA 4.0 or CC BY 4.0); no source photos are redistributed.",
                    "results": results,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
