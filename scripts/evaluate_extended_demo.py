"""Reproducible selected-target localization diagnostic, not dataset mAP."""

import argparse
import json
import platform
import resource
import time
from pathlib import Path

from PIL import Image

from visual_core.config import Settings
from visual_core.engine import Engine, Options


def iou(a, b):
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])

    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def selected_coverage(predictions, annotation):
    width, height = annotation["width"], annotation["height"]
    targets = annotation["targets"]
    used = set()
    rows = []
    for target in targets:
        target_box = [v / (width if i % 2 == 0 else height) for i, v in enumerate(target["box"])]
        matches = [
            (iou(p["box"], target_box), i)
            for i, p in enumerate(predictions)
            if i not in used and p.get("box") and p["category"] == target["category"]
        ]
        best, index = max(matches, default=(0.0, -1))
        if best >= 0.5:
            used.add(index)
        rows.append(
            {
                "category": target["category"],
                "best_iou": best,
                "matched": best >= 0.5,
                "raw_score": predictions[index]["score"] if best >= 0.5 else None,
            }
        )
    return {
        "selected_targets": len(targets),
        "matched": len(used),
        "targets": rows,
        "metric": "selected visible targets at same-class one-to-one IoU>=0.5; not exhaustive precision, dataset recall or mAP",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--image", type=Path, default=Path("docs/assets/demo/park.jpg"))
    parser.add_argument(
        "--annotation", type=Path, default=Path("docs/assets/demo/park-annotations.json")
    )
    parser.add_argument(
        "--input-report", type=Path, help="Score already recorded real inference JSON"
    )
    parser.add_argument("--baseline-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    annotation = json.loads(args.annotation.read_text())
    if args.input_report:
        result = json.loads(args.input_report.read_text())
    else:
        if not args.models:
            parser.error("--models or --input-report is required")
        image = Image.open(args.image).convert("RGB")
        engine = Engine(
            Settings(models=args.models, device="cpu", threads=4, tokens={"eval": "x" * 32})
        )
        started = time.perf_counter()
        predictions, _, _, detail = engine._analyze_image(image, Options())
        result = {
            "seconds": time.perf_counter() - started,
            "detail": detail,
            "predictions": predictions,
            "hardware": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "threads": 4,
                "device": "cpu",
                "peak_rss_native_units": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            },
        }
    result["selected_coverage"] = selected_coverage(result["predictions"], annotation)
    report = {"annotation": annotation, "current": result}
    if args.baseline_report:
        baseline = json.loads(args.baseline_report.read_text())
        baseline["selected_coverage"] = selected_coverage(baseline["predictions"], annotation)
        report["baseline"] = baseline
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: value["selected_coverage"]
                for key, value in report.items()
                if key != "annotation"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
