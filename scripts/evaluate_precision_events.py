"""Development diagnostic: repeat pre-existing selected targets and observed false boxes.

Not a new independent test, not exhaustive precision or mAP. Only public licensed inputs.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from scripts.evaluate_real_events import iou, selected_match
from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.media import image_rgb

CASES = {
    "market.jpg": (
        "real-event-annotations.json",
        "real-event-retest.json",
        {
            "object.vehicle.boat",
            "object.vehicle.tractor",
            "object.electronics.audio_mixer",
            "object.sports.basketball_hoop",
        },
    ),
    "dj-holdout.jpg": (
        "real-event-holdout-annotations.json",
        "real-event-holdout-results.json",
        {"object.vehicle.car", "object.furniture.bed", "object.nature.waterfall"},
    ),
}
SUPPORTED = {"crop_supported", "cross_detector"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1] / "docs/benchmarks"
    engine = Engine(
        Settings(models=args.models, device="cpu", threads=args.threads, tokens={"eval": "x" * 32})
    )
    results = {}
    for fname, (annotation, prior, false_classes) in CASES.items():
        spec = next(
            r for r in json.loads((root / annotation).read_text())["images"] if r["file"] == fname
        )
        earlier = json.loads((root / prior).read_text())["results"][fname]
        # Freeze original false boxes from the prior review, not from new outputs.
        targets = [
            r for r in earlier["predictions"] if r.get("box") and r["category"] in false_classes
        ]
        raw = (args.images / fname).read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError("Source image changed")
        image = image_rgb(raw, engine.settings.max_pixels)
        started = time.perf_counter()
        rows, _, _, detail = engine._analyze_image(
            image, Options(detect_people=False, extended_vocabulary="required")
        )
        elapsed = time.perf_counter() - started
        localized = [r for r in rows if r.get("box")]
        supported = [r for r in localized if r.get("evidence_level") in SUPPORTED]
        tracked = []
        for prior_row in targets:
            matches = [
                (iou(prior_row["box"], r["box"]), r)
                for r in localized
                if prior_row["category"] == r["category"]
            ]
            best = max(matches, key=lambda pair: pair[0], default=(0, None))
            tracked.append(
                {
                    "category": prior_row["category"],
                    "prior_box": prior_row["box"],
                    "prior_score": prior_row["score"],
                    "overlap": best[0],
                    "candidate_still_present": best[0] >= 0.5,
                    "supported_still_present": any(
                        i >= 0.5 and r.get("evidence_level") in SUPPORTED for i, r in matches
                    ),
                    "new_evidence": best[1].get("evidence_level") if best[1] else None,
                    "new_crop_evidence": best[1].get("crop_evidence") if best[1] else None,
                }
            )
        results[fname] = {
            "source": spec,
            "seconds": elapsed,
            "detector_passes": detail["detector_passes"],
            "prior_localized": earlier["localized_candidates"],
            "raw_localized": len(localized),
            "supported_localized": len(supported),
            "prior_selected": earlier["selected_match"],
            "raw_selected": selected_match(localized, spec),
            "supported_selected": selected_match(supported, spec),
            "previous_false_box_retest": tracked,
            "predictions": rows,
            "detail": detail,
        }
        args.output.write_text(
            json.dumps(
                {
                    "protocol": "Fixed prior development cases, no exhaustive negatives or general precision estimate. Raw and supported evidence views compared. CPU timings include concurrent validation and should not be treated as isolated latency.",
                    "threads": args.threads,
                    "results": results,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            fname,
            elapsed,
            len(localized),
            len(supported),
            results[fname]["raw_selected"]["matched"],
            results[fname]["supported_selected"]["matched"],
            sum(x["supported_still_present"] for x in tracked),
            flush=True,
        )


if __name__ == "__main__":
    main()
