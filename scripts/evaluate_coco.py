"""Diagnostic subset of COCO 2017 validation, not official COCO mAP.
Dataset must be the detection-datasets/coco validation parquet pinned in docs.
No images or annotations are redistributed by this repo.
"""

import argparse
import io
import json
import random
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.taxonomy import object_id

CLASSES = "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush".split(
    "|"
)


def iou(a, b):
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    overlap = max(0, right - left) * max(0, bottom - top)

    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    return overlap / max(1e-12, area(a) + area(b) - overlap)


def score(samples, threshold):
    tp = fp = fn = covered = 0
    by_category = defaultdict(lambda: [0, 0, 0])
    for gt, detections in samples:
        used = set()
        accepted = [x for x in detections if x["score"] >= threshold]
        covered += bool(accepted)
        for p in sorted(accepted, key=lambda r: r["score"], reverse=True):
            matches = [
                (iou(p["box"], box), i)
                for i, (category, box) in enumerate(gt)
                if category == p["category"] and i not in used
            ]
            best = max(matches, default=(0, -1))
            if best[0] >= 0.5:
                used.add(best[1])
                tp += 1
                by_category[p["category"]][0] += 1
            else:
                fp += 1
                by_category[p["category"]][1] += 1
        for i, (category, _) in enumerate(gt):
            if i not in used:
                fn += 1
                by_category[category][2] += 1

    def metrics(p, f, n):
        precision = p / max(p + f, 1)
        recall = p / max(p + n, 1)
        return {
            "tp": p,
            "fp": f,
            "fn": n,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        }

    return {
        "threshold": threshold,
        **metrics(tp, fp, fn),
        "image_coverage": covered / max(len(samples), 1),
        "categories": {k: metrics(*v) for k, v in sorted(by_category.items())},
    }


def main():
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sample", type=int, default=48)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    file = pq.ParquetFile(a.parquet)
    selected = set(random.Random(a.seed).sample(range(file.metadata.num_rows), a.sample))
    engine = Engine(
        Settings(models=a.models, tokens={"eval": "x" * 32}, device="cpu", threads=a.threads)
    )
    # A single warmup, not included in image timings.
    start = time.perf_counter()
    engine._detect(Image.new("RGB", (640, 480), "white"), 0.05)
    warmup = time.perf_counter() - start
    samples = []
    ids = []
    timings = []
    full_timings = []
    row_index = 0
    vectors = []
    for batch in file.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            i = row_index
            row_index += 1
            if i not in selected:
                continue
            image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            gt = [
                (
                    object_id(CLASSES[k]),
                    [
                        b[0] / row["width"],
                        b[1] / row["height"],
                        b[2] / row["width"],
                        b[3] / row["height"],
                    ],
                )
                for k, b in zip(row["objects"]["category"], row["objects"]["bbox"])
            ]
            started = time.perf_counter()
            detect = engine._detect(image, 0.05)
            timings.append(time.perf_counter() - started)
            samples.append((gt, detect))
            ids.append(row["image_id"])
            if len(samples) <= 12:
                started = time.perf_counter()
                pred, vector, _ = engine.analyze_image(image, Options())
                elapsed = time.perf_counter() - started
                assert vector is not None and np.isfinite(vector).all()
                full_timings.append(elapsed)
                vectors.append(vector)
            print(f"processed {len(samples)}/{a.sample}", flush=True)
        if len(samples) >= a.sample:
            break
    result = {
        "dataset": "detection-datasets/coco: val shard 0, cf0b22332314a937e9dc8a1957b21725430bb41d",
        "protocol": "Seeded subset; greedy same-category one-to-one IoU>=0.5. Parquet omits iscrowd, so crowd adjustment unavailable; not official mAP. Thresholds not fitted on test set.",
        "sample": len(samples),
        "image_ids": ids,
        "seed": a.seed,
        "thresholds": [score(samples, t) for t in (0.35, 0.55, 0.75, 0.8, 0.9)],
        "detector_load_and_warmup_seconds": warmup,
        "warm_detector_ms": {
            f"p{q}": float(np.percentile(timings, q) * 1000) for q in (50, 95, 99)
        },
        "balanced_first_image_load_included_seconds": full_timings[0],
        "balanced_warm_ms": {
            f"p{q}": float(np.percentile(full_timings[1:], q) * 1000) for q in (50, 95, 99)
        },
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(result, indent=2))
    print([{k: v for k, v in r.items() if k != "categories"} for r in result["thresholds"]])


if __name__ == "__main__":
    main()
