"""Paired COCO diagnostic: bounded multi-scale vs global inference, not official AP."""

import argparse
import io
import json
import platform
import random
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.evaluate_coco import CLASSES, iou, score
from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.taxonomy import object_id
from visual_core.tiling import area


def sizes(samples, threshold):
    result = {}
    for cutoff in (0.01, 0.001, 0.0001):
        total = matched = 0
        for gt, rows in samples:
            used = set()
            for p in sorted(rows, key=lambda x: -x["score"]):
                if p["score"] < threshold:
                    continue
                choices = [
                    (iou(p["box"], box), i)
                    for i, (name, box) in enumerate(gt)
                    if name == p["category"] and i not in used
                ]
                best, index = max(choices, default=(0, -1))
                if best >= 0.5:
                    used.add(index)
            for i, (_, box) in enumerate(gt):
                if area(box) < cutoff:
                    total += 1
                    matched += i in used
        result[str(cutoff)] = {
            "matched": matched,
            "total": total,
            "recall": matched / total if total else None,
        }
    return result


def main():
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser()
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sample", type=int, default=12)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tiles", type=int, default=4)
    p.add_argument("--tile-size", type=int, default=320)
    p.add_argument("--occlusion-count", type=int, default=4)
    p.add_argument("--detectors", nargs="+", default=["detector"])
    a = p.parse_args()
    file = pq.ParquetFile(a.parquet)
    selected = set(random.Random(a.seed).sample(range(file.metadata.num_rows), a.sample))
    data = []
    row_idx = -1
    for batch in file.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            row_idx += 1
            if row_idx not in selected:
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
            data.append((row["image_id"], image, gt))
        if len(data) == a.sample:
            break
    results = {
        "dataset": "COCO 2017 val pinned shard cf0b22332314a937e9dc8a1957b21725430bb41d",
        "image_ids": [v[0] for v in data],
        "sample": len(data),
        "seed": a.seed,
        "protocol": "Paired class-aware greedy one-to-one IoU>=.5. Crowd flag absent; not official AP. Raw candidates at .05, fixed post-fusion threshold sweep.",
        "occlusion_protocol": "Opaque rectangle covering left 25% of largest annotated box; not measured visible area.",
        "hardware": {
            "platform": platform.platform(),
            "threads": a.threads,
            "processor": platform.processor(),
        },
        "tile_size": a.tile_size,
        "tile_budget": a.tiles,
        "detectors": {},
    }
    for detector in a.detectors:
        engine = Engine(
            Settings(models=a.models, tokens={"eval": "x" * 32}, device="cpu", threads=a.threads)
        )
        opts = {
            mode: Options(
                objects=True,
                scenes=False,
                attributes=False,
                activities=False,
                embeddings=False,
                tiling="off" if mode == "global" else "on",
                tile_size=a.tile_size,
                tile_budget=a.tiles,
                object_threshold=0.05,
                detector=detector,
                extended_vocabulary="off",
            )
            for mode in ("global", "tiled")
        }
        start = time.perf_counter()
        engine.detect_multiscale(Image.new("RGB", (640, 480), "white"), opts["global"])
        measured = {"load_warmup_seconds": time.perf_counter() - start}
        for mode, option in opts.items():
            timings = []
            samples = []
            occlusions = []
            passes = []
            for n, (image_id, image, gt) in enumerate(data):
                start = time.perf_counter()
                rows, detail = engine.detect_multiscale(image, option)
                timings.append(time.perf_counter() - start)
                passes.append(detail["detector_passes"])
                samples.append((gt, rows))
                if n < a.occlusion_count and gt:
                    label, box = max(gt, key=lambda x: area(x[1]))
                    blocked = image.copy()
                    w, h = blocked.size
                    ImageDraw.Draw(blocked).rectangle(
                        (
                            round(box[0] * w),
                            round(box[1] * h),
                            round((box[0] + 0.25 * (box[2] - box[0])) * w),
                            round(box[3] * h),
                        ),
                        fill=(128, 128, 128),
                    )
                    pred, _ = engine.detect_multiscale(blocked, option)
                    occlusions.append((label, box, rows, pred))
                print(detector, mode, n + 1, len(data), flush=True)
            metrics = []
            for threshold in (0.35, 0.55, 0.75, 0.9):
                s = score(samples, threshold)
                s["small_relative_recall"] = sizes(samples, threshold)

                def detected(label, box, rows):
                    return any(
                        p["score"] >= threshold
                        and p["category"] == label
                        and iou(p["box"], box) >= 0.5
                        for p in rows
                    )

                s["controlled_occlusion"] = {
                    "objects": len(occlusions),
                    "matched_clear": sum(detected(label, b, x) for label, b, x, _ in occlusions),
                    "matched_masked": sum(detected(label, b, y) for label, b, _, y in occlusions),
                }
                metrics.append(s)
            measured[mode] = {
                "metrics": metrics,
                "passes": passes,
                "latency_ms": {
                    f"p{q}": float(np.percentile(timings, q) * 1000) for q in (50, 95, 99)
                },
                "images_per_minute": 60 * len(timings) / sum(timings),
            }
        results["detectors"][detector] = measured
        results["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        a.output.write_text(json.dumps(results, indent=2))
        del engine


if __name__ == "__main__":
    main()
