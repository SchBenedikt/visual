"""Frozen validation-only raw-score threshold control for the learned verifier.

This negative control separates learned ranking improvements from merely moving
an operating threshold. The held-out baseline proposals are read only after the
raw threshold has been selected and frozen.
"""

import argparse
import contextlib
import hashlib
import io
import json
import time
from pathlib import Path

from PIL import Image

from scripts.evaluate_official import coco_eval, coco_mapping, mapped_detections
from scripts.evaluate_region_probe_detector import ANNOTATION_SHA
from scripts.train_proposal_verifier import BASE_THRESHOLD, PROPOSAL_FLOOR, passes
from scripts.train_region_probe import SHARD_HASHES, digest, write_json
from visual_core.model_registry import verify

THRESHOLDS = (0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)


def measure(records, annotations, mapping, threshold):
    det, unmapped = mapped_detections(records, {r["image_id"]: r for r in records}, mapping)
    if unmapped:
        raise ValueError("Unmapped detection categories")
    with contextlib.redirect_stdout(io.StringIO()):
        result = coco_eval(annotations, det, [r["image_id"] for r in records], threshold)
    total = result["fixed_score"]["by_area"]["all"]
    total["f1"] = 2 * total["tp"] / max(1, 2 * total["tp"] + total["fp"] + total["fn"])
    total["fdr"] = total["fp"] / max(1, total["tp"] + total["fp"])
    return result


def choose_threshold(baseline, attempts):
    def key(item):
        threshold, result = item
        return (
            passes(baseline, result),
            result["fixed_score"]["by_area"]["all"]["f1"],
            -abs(threshold - BASE_THRESHOLD),
            -threshold,
        )

    return max(attempts, key=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--freeze-only",
        action="store_true",
        help="Freeze raw-control validation rule without reading holdout results",
    )
    args = parser.parse_args()
    if digest(args.val) != SHARD_HASHES["val"] or digest(args.annotations) != ANNOTATION_SHA:
        raise ValueError("Unexpected public dataset revision")
    verify(args.models, "detector")
    manifest_path = args.trial / "selection.json"
    manifest = json.loads(manifest_path.read_text())
    frozen = json.loads((args.trial / "frozen-rule.json").read_text())
    if digest(manifest_path) != frozen["selection_sha256"]:
        raise ValueError("Frozen selection mismatch")
    from filelock import FileLock

    mapping = coco_mapping(json.loads(args.annotations.read_text())["categories"])
    original = json.loads((args.trial / "validation-report.json").read_text())["baseline"]
    frozen_path = args.trial / "frozen-threshold-control.json"
    with FileLock(str(frozen_path) + ".lock", timeout=300):
        if frozen_path.is_file():
            control = json.loads(frozen_path.read_text())
            if (
                control["selection_sha256"] != digest(manifest_path)
                or control["software_sha256"] != digest(__file__)
                or control["validation"]["baseline"] != original
            ):
                raise ValueError("Frozen threshold control mismatch")
        else:
            import pyarrow.parquet as pq

            from visual_core.config import Settings
            from visual_core.engine import Engine

            table = pq.read_table(args.val)
            engine = Engine(
                Settings(
                    models=args.models,
                    tokens={"pilot": "x" * 32},
                    threads=args.threads,
                    device="cpu",
                )
            )
            start = time.perf_counter()
            rows = []
            for group in manifest["splits"]["validation"]:
                row = table.slice(group["row"], 1).to_pylist()[0]
                raw = row["image"]["bytes"]
                if (
                    row["image_id"] != group["image_id"]
                    or hashlib.sha256(raw).hexdigest() != group["sha256"]
                ):
                    raise ValueError("Frozen image changed")
                with (
                    Image.open(io.BytesIO(raw)) as original_image,
                    original_image.convert("RGB") as image,
                ):
                    rows.append(
                        {
                            "image_id": row["image_id"],
                            "width": image.width,
                            "height": image.height,
                            "predictions": engine._detect(image, PROPOSAL_FLOOR),
                        }
                    )
            seconds = time.perf_counter() - start
            attempts = [(t, measure(rows, args.annotations, mapping, t)) for t in THRESHOLDS]
            baseline = dict(attempts)[BASE_THRESHOLD]
            if (
                baseline["fixed_score"] != original["fixed_score"]
                or baseline["metrics"] != original["metrics"]
            ):
                raise ValueError(
                    "Replayed raw validation baseline disagrees with the original benchmark"
                )
            # Keep the original measured raw baseline as the exact reference;
            # official metric equality above verifies the independently replayed predictions.
            t, selected = choose_threshold(baseline, attempts)
            control = {
                "scope": "Raw detector threshold-only control, no learned reranking",
                "selection_sha256": digest(manifest_path),
                "software_sha256": digest(__file__),
                "validation_inference_seconds": seconds,
                "validation_replay_threads": args.threads,
                "thresholds": THRESHOLDS,
                "threshold": t,
                "validation": {
                    "baseline": original,
                    "selected": selected,
                    "gate_passed": passes(baseline, selected),
                    "candidates": [
                        {"threshold": threshold, "metrics": result}
                        for threshold, result in attempts
                    ],
                },
            }
            write_json(frozen_path, control)
    t = control["threshold"]
    if args.freeze_only:
        print("Frozen raw threshold control", t, control["validation"]["gate_passed"])
        return
    # The control threshold is now frozen; only now read held-out proposals.
    raw_test = json.loads((args.trial / "test-rows.json").read_text())["baseline"]
    test_ids = [r["image_id"] for r in raw_test]
    if test_ids != [r["image_id"] for r in manifest["splits"]["test"]]:
        raise ValueError("Held-out proposal manifest mismatch")
    b = measure(raw_test, args.annotations, mapping, BASE_THRESHOLD)
    c = measure(raw_test, args.annotations, mapping, t)
    control["test"] = {
        "baseline": b,
        "selected": c,
        "gate_passed": control["validation"]["gate_passed"] and passes(b, c),
    }
    write_json(args.trial / "threshold-control-report.json", control)
    print(
        "Raw threshold control",
        t,
        control["test"]["selected"]["fixed_score"]["by_area"]["all"],
        control["test"]["gate_passed"],
    )


if __name__ == "__main__":
    main()
