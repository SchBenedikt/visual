"""Native MPS/CPU feasibility smoke on a public prior training image, no quality claim."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from PIL import Image

from scripts.evaluate_bulk_multisource import NativeRF, model_pins, native_pools
from scripts.train_region_probe import digest, write_json
from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.media import image_rgb
from visual_core.model_registry import DEFAULT_MODELS, verify

BASE = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu"), required=True)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--primary-only", action="store_true")
    args = p.parse_args()
    import pyarrow.parquet as pq
    import torch

    from scripts.train_region_probe import SHARD_HASHES

    if digest(args.val) != SHARD_HASHES["val"]:
        raise ValueError("Unverified dataset")
    group = json.loads((BASE / "docs/benchmarks/multiview-admission/selection.json").read_text())[
        "splits"
    ]["train"][0]
    found = None
    for batch in pq.ParquetFile(args.val).iter_batches(
        batch_size=24, columns=["image_id", "image"], use_threads=False
    ):
        for item in batch.to_pylist():
            if item["image_id"] == group["image_id"]:
                found = item["image"]["bytes"]
                break
        if found is not None:
            break
    if found is None or hashlib.sha256(found).hexdigest() != group["sha256"]:
        raise ValueError("Prior training smoke image checksum mismatch")
    result = {
        "scope": "Previously used public training image; feasibility only, no accuracy measurement",
        "prior_image_id": group["image_id"],
        "device": args.device,
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "mps_recommended_bytes": torch.mps.recommended_max_memory()
        if args.device == "mps"
        else None,
        "model_pins": model_pins(args.models),
    }
    engine = Engine(
        Settings(
            models=args.models, device=args.device, threads=args.threads, tokens={"pilot": "x" * 32}
        )
    )
    if args.primary_only:
        rf = NativeRF(args.models / "rf-detr-large", args.device)
        with image_rgb(found, engine.settings.max_pixels) as image:
            pools, timing = native_pools(engine, rf, image)
        result["primary"] = {"pools": {k: len(v) for k, v in pools.items()}, "timing": timing}
    else:
        for k in DEFAULT_MODELS:
            verify(args.models, k)
        with image_rgb(found, engine.settings.max_pixels) as image:
            regions = []
            events = []
            start = time.perf_counter()
            rows, vec, text, detail = engine._analyze_image(
                image, Options(), report_stage=lambda *x: events.append(x), region_sink=regions
            )
            result["full_hybrid"] = {
                "seconds": time.perf_counter() - start,
                "predictions": len(rows),
                "embedding_dimension": len(vec),
                "regions": len(regions),
                "stages": events,
                "analysis": detail,
            }
            if (
                detail["extended_vocabulary"]["status"] != "applied"
                or detail["source_specialization"]["status"] != "applied"
                or "generative" not in detail
            ):
                raise RuntimeError("Optional full hybrid stages not actually applied")
            write_json(args.output, result)
            # SAM is an explicit region-mask service; release the prior model cache before testing it.
            engine.models.clear()
            engine.category_bank.clear()
            gc.collect()
            if args.device == "mps":
                torch.mps.empty_cache()
            boxes = [r["box"] for r in rows if r.get("box") is not None]
            preview = image.copy()
            preview.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            start = time.perf_counter()
            mask = engine.segment(preview, boxes[0] if boxes else [0.2, 0.2, 0.7, 0.7])
            preview.close()
            result["sam_mask_smoke"] = {
                "seconds": time.perf_counter() - start,
                "width": mask["width"],
                "height": mask["height"],
                "runs": len(mask["counts"]),
                "model": mask["model"],
            }
    if args.device == "mps":
        result["mps_allocated_bytes"] = torch.mps.current_allocated_memory()
        result["mps_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
    write_json(args.output, result)
    print("Native smoke completed", args.device, args.primary_only, flush=True)


if __name__ == "__main__":
    main()
