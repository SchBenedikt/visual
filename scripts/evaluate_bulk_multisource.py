"""Large disjoint native multi-source proposal/admission study, research only.

Bounded streaming preparation, one atomic checkpoint per capture, and frozen
validation selection before held-out inference. No production model changes.
"""

import argparse
import gc
import hashlib
import io
import json
import random
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import evaluate_adaptive_proposals as prior
from scripts import evaluate_rf_detr as rf_model
from scripts import train_multiview_admission as previous
from scripts.analyze_proposal_verifier import counts, paired_bootstrap, proposal_ceiling
from scripts.evaluate_official import coco_mapping
from scripts.train_proposal_verifier import fit, logit, official_training_targets, predict, sigmoid
from scripts.train_region_probe import digest, fingerprint, write_json
from visual_core.config import Settings
from visual_core.engine import QUALITY, Engine
from visual_core.model_registry import MODELS, verify
from visual_core.source_specialization import COCO_NAMES
from visual_core.taxonomy import object_id
from visual_core.tiling import area, fuse, overlap, remap, tile_grid

BASE = Path(__file__).resolve().parents[1]
SEED = 20270109
SIZES = {"train": 320, "validation": 96, "test": 128}
FLOOR = 0.30
FINE_SIDE = 224
FINE_BUDGET = 6
WEIGHTS = (0.50, 1.0)
THRESHOLDS = (0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
CLASSES = {object_id(k): i for i, k in enumerate(COCO_NAMES)}
FEATURES = (
    "native_score_logit",
    "log_area",
    "log_aspect",
    "edge_truncated",
    "is_rf",
    "is_global",
    "is_fine",
    "cross_detector_support_iou",
    "cross_detector_support_score",
    "same_detector_other_view_iou",
    "same_detector_other_view_score",
    "other_class_overlap",
    "log_supporting_views",
    "crop_edge_margin",
)
RF = BASE / "docs/benchmarks/multiview-admission/rf-detr/model-manifest.json"


def select_images(metadata, annotation_data):
    docs = BASE / "docs/benchmarks"
    excluded, hashes, fingerprints, references = prior.prior_references(docs)
    for path in (
        docs / "proposal-verifier-selection.json",
        docs / "adaptive-proposals/selection.json",
        docs / "complementary-dino/selection.json",
        docs / "multiview-admission/selection.json",
        docs / "integrated-multiview/selection.json",
        docs / "rf-corroboration/selection.json",
    ):
        data = json.loads(path.read_text())
        references[str(path.relative_to(docs))] = digest(path)
        excluded.update(data["excluded_image_ids"])
        for rows in data["splits"].values():
            for row in rows:
                excluded.add(row["image_id"])
                hashes.add(row["sha256"])
                fingerprints.add(int(row["dhash"], 16))
    valid = {r["id"]: r for r in annotation_data["images"]}
    for row in metadata:
        if row["image_id"] in excluded:
            hashes.add(row["sha256"])
            fingerprints.add(row["dhash"])
    historic = set(fingerprints)
    exclusions = sorted(excluded)
    order = [
        i
        for i, r in enumerate(metadata)
        if r["image_id"] in valid and r["image_id"] not in excluded
    ]
    random.Random(SEED).shuffle(order)
    selected = []
    splits = {}
    cursor = 0
    for split, n in SIZES.items():
        rows = []
        while len(rows) < n and cursor < len(order):
            index = order[cursor]
            cursor += 1
            r = metadata[index]
            image_id, sha, dhash = r["image_id"], r["sha256"], r["dhash"]
            if (
                image_id in excluded
                or sha in hashes
                or any((dhash ^ old).bit_count() <= 4 for old in fingerprints)
            ):
                continue
            if r["size"] != (valid[image_id]["width"], valid[image_id]["height"]):
                raise ValueError("Image dimensions differ")
            excluded.add(image_id)
            hashes.add(sha)
            fingerprints.add(dhash)
            selected.append(dhash)
            rows.append(
                {"row": index, "image_id": image_id, "sha256": sha, "dhash": f"{dhash:016x}"}
            )
        if len(rows) != n:
            raise ValueError(f"Insufficient disjoint {split} images: {len(rows)}/{n}")
        splits[split] = rows
    return {
        "schema": "visual-bulk-multisource-v1",
        "seed": SEED,
        "splits": splits,
        "excluded_image_ids": exclusions,
        "references": references,
        "shard_sha256": prior.SHARD_HASHES["val"],
        "annotation_sha256": prior.ANNOTATION_SHA,
        "near_duplicate_max_bits": 4,
        "minimum_dhash_distance_to_prior": min(
            (a ^ b).bit_count() for a in selected for b in historic
        ),
        "minimum_selected_dhash_distance": min(
            (a ^ b).bit_count() for i, a in enumerate(selected) for b in selected[:i]
        ),
    }


def prepare(val, annotations, captures):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(val)
    sp, ap = captures / "selection.json", captures / "annotations.json"
    data = json.loads(annotations.read_text())
    if sp.exists():
        selection = json.loads(sp.read_text())
        if (
            selection["schema"] != "visual-bulk-multisource-v1"
            or selection["shard_sha256"] != prior.SHARD_HASHES["val"]
            or selection["annotation_sha256"] != prior.ANNOTATION_SHA
            or {k: len(v) for k, v in selection["splits"].items()} != SIZES
        ):
            raise ValueError("Frozen capture resume differs")
    else:
        if captures.exists() and any(captures.iterdir()):
            raise ValueError("Refuse unverified existing capture directory")
        metadata = []
        for batch in parquet.iter_batches(
            batch_size=24, columns=["image_id", "image"], use_threads=False
        ):
            for row in batch.to_pylist():
                raw = row["image"]["bytes"]
                with Image.open(io.BytesIO(raw)) as im:
                    metadata.append(
                        {
                            "image_id": row["image_id"],
                            "size": im.size,
                            "sha256": hashlib.sha256(raw).hexdigest(),
                            "dhash": fingerprint(im),
                        }
                    )
        selection = select_images(metadata, data)
        write_json(sp, selection)
    subset = prior.annotation_subset(data, selection)
    if ap.exists() and json.loads(ap.read_text()) != subset:
        raise ValueError("Frozen annotation resume differs")
    write_json(ap, subset)
    del data, subset
    gc.collect()
    selected = {r["image_id"]: r for rows in selection["splits"].values() for r in rows}
    for key, group in list(selected.items()):
        existing = captures / f"{key}.image"
        if existing.is_file():
            if digest(existing) != group["sha256"]:
                raise ValueError("Existing capture checksum differs")
            selected.pop(key)
    if selected:
        for batch in parquet.iter_batches(
            batch_size=24, columns=["image_id", "image"], use_threads=False
        ):
            for row in batch.to_pylist():
                group = selected.pop(row["image_id"], None)
                if group is None:
                    continue
                raw = row["image"]["bytes"]
                if hashlib.sha256(raw).hexdigest() != group["sha256"]:
                    raise ValueError("Frozen capture bytes changed")
                valid_disk(captures)
                target = captures / f"{group['image_id']}.image"
                partial = target.with_suffix(".part")
                partial.write_bytes(raw)
                partial.replace(target)
    if selected:
        raise ValueError("Missing selected source captures")
    print("Frozen large image groups", digest(sp), flush=True)


def valid_disk(path, reserve_gib=15):
    if shutil.disk_usage(path).free < reserve_gib * 1024**3:
        raise RuntimeError("Free storage dropped below the research reserve")
    if sys.platform == "darwin" and shutil.disk_usage("/System/Volumes/Data").free < 5 * 1024**3:
        raise RuntimeError("Internal disk dropped below the 5 GiB safety reserve")


def model_pins(models):
    native = {
        k: digest(verify(models, k) / "visual-manifest.json") for k in ("detector", "semantic")
    }
    r = json.loads(RF.read_text())
    rf = models / "rf-detr-large"
    if any(digest(rf / name) != expected for name, expected in r["sha256"].items()):
        raise ValueError("RF checkpoint mismatch")
    # Optional weights may still be staging when the primary-only trial starts;
    # freeze exact planned upstream revisions here, verify actual manifests in
    # the separate full-hybrid protocol before any optional inference.
    return {
        "native": native,
        "rf": r,
        "planned_optional": {
            k: list(MODELS[k])
            for k in ("open_vocabulary", "open_vocabulary_owl", "generative", "segmentation")
        },
    }


class NativeRF:
    def __init__(self, path, device):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.torch = torch
        self.device = device
        common = {"local_files_only": True, "trust_remote_code": False}
        self.processor = AutoImageProcessor.from_pretrained(path, **common)
        self.model = (
            AutoModelForObjectDetection.from_pretrained(path, use_safetensors=True, **common)
            .eval()
            .to(device)
        )

    def detect(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model(**{k: v.to(self.device) for k, v in inputs.items()})
        result = self.processor.post_process_object_detection(
            out, threshold=FLOOR, target_sizes=[(image.height, image.width)]
        )[0]
        items, unknown = rf_model.normalize(result, self.model, image)
        if self.device == "mps":
            self.torch.mps.synchronize()
        return [dict(r, model=rf_model.MODEL, revision=rf_model.REVISION) for r in items], unknown


def native_pools(engine, rf, image):
    start = time.perf_counter()
    global_raw = [dict(r, source="global") for r in engine._detect(image, FLOOR)]
    native_global = [r for r in global_raw if r["score"] >= QUALITY["object"]]
    uniform = prior.uniform_plan(image, global_raw)
    base_raw = global_raw.copy()
    for tile in uniform:
        with image.crop(tile.bounds()) as crop:
            base_raw.extend(remap(r, tile, *image.size) for r in engine._detect(crop, FLOOR))
    base_native = [r for r in base_raw if r["score"] >= QUALITY["object"]]
    baseline = fuse(base_native) if uniform else base_native
    seconds_base = time.perf_counter() - start
    raw = base_raw.copy()
    fine = tile_grid(*image.size, FINE_SIDE, 0.25, FINE_BUDGET) if max(image.size) >= 480 else []
    fine = [t for t in fine if t not in uniform]
    for tile in fine:
        with image.crop(tile.bounds()) as crop:
            raw.extend(
                dict(remap(r, tile, *image.size), source="fine")
                for r in engine._detect(crop, FLOOR)
            )
    rt_raw = raw.copy()
    g, unknown = rf.detect(image)
    raw.extend(dict(r, source="rf_global") for r in g)
    # RF sees full frame and same bounded fine grid, not a second unbounded uniform sweep.
    for tile in fine:
        with image.crop(tile.bounds()) as crop:
            items, n = rf.detect(crop)
            unknown += n
            raw.extend(dict(remap(r, tile, *image.size), source="rf_fine") for r in items)
    pool = fuse(raw)
    elapsed = time.perf_counter() - start
    return {
        "baseline": baseline,
        "baseline_raw": base_raw,
        "rt_raw": rt_raw,
        "candidate_raw": raw,
        "pool": pool,
    }, {
        "baseline_seconds": seconds_base,
        "candidate_seconds": elapsed,
        "baseline_passes": 1 + len(uniform),
        "candidate_passes": 2 + len(uniform) + 2 * len(fine),
        "rf_unmapped": unknown,
        "people_regions": [
            r["box"] for r in native_global if r["category"] == "object.other.person"
        ],
        "global_detections": len(native_global),
        "pre_merge": len(base_native),
        "uniform_tiles": [t.normalized(*image.size) for t in uniform],
        "fine_tiles": [t.normalized(*image.size) for t in fine],
    }


def box_iou(a, b):
    v = overlap(a, b)
    return v / max(area(a) + area(b) - v, 1e-12)


def features(pool, raw):
    output = []
    for r in pool:
        box = r["box"]
        w = box[2] - box[0]
        h = box[3] - box[1]
        m = r["model"]
        view = (r["source"], tuple(r.get("tile", ())))
        cross, same, other = (0.0, 0.0), (0.0, 0.0), 0.0
        views = set()
        for v in raw:
            iou = box_iou(box, v["box"])
            vv = (v["source"], tuple(v.get("tile", ())))
            if v["category"] != r["category"]:
                other = max(other, iou)
                continue
            if v.get("edge_truncated"):
                continue
            if v["model"] != m:
                cross = max(cross, (iou, v["score"]))
            elif vv != view:
                same = max(same, (iou, v["score"]))
            if iou >= 0.4 and (v["model"] != m or vv != view):
                views.add((v["model"], vv))
        x1, y1, x2, y2 = r.get("tile", [0, 0, 1, 1])
        margin = min(
            (box[0] - x1) / (x2 - x1),
            (box[1] - y1) / (y2 - y1),
            (x2 - box[2]) / (x2 - x1),
            (y2 - box[3]) / (y2 - y1),
        )
        cls = np.zeros(len(CLASSES))
        cls[CLASSES[r["category"]]] = 1
        output.append(
            np.r_[
                [
                    logit(r["score"]),
                    np.log(max(w * h, 1e-8)),
                    np.log(w / h),
                    float(r.get("edge_truncated", False)),
                    float(m == rf_model.MODEL),
                    float(r["source"] in ("global", "rf_global")),
                    float(r["source"] in ("fine", "rf_fine")),
                    cross[0],
                    cross[1],
                    same[0],
                    same[1],
                    other,
                    np.log1p(len(views)),
                    margin,
                ],
                cls,
            ]
        )
    return np.asarray(output, dtype=float).reshape(-1, len(FEATURES) + len(CLASSES))


def record(row, pool):
    return {
        "image_id": row["image_id"],
        "width": row["width"],
        "height": row["height"],
        "predictions": row["pools"][pool],
    }


def capture(groups, captures, engine, rf, checkpoint, limit, reserve, deadline=None):
    output = []
    checkpoint.mkdir(parents=True, exist_ok=True)
    for group in groups:
        p = captures / f"{group['image_id']}.image"
        saved = checkpoint / f"{group['image_id']}.json"
        if digest(p) != group["sha256"]:
            raise ValueError("Source mismatch")
        if saved.is_file():
            row = json.loads(saved.read_text())
        elif limit[0] == 0 or (deadline is not None and time.monotonic() >= deadline):
            return None
        else:
            valid_disk(checkpoint, reserve)
            from visual_core.media import image_rgb

            with image_rgb(p.read_bytes(), engine.settings.max_pixels) as image:
                pools, times = native_pools(engine, rf, image)
                row = {
                    "image_id": group["image_id"],
                    "source_sha256": group["sha256"],
                    "width": image.width,
                    "height": image.height,
                    "pools": pools,
                    "timing": times,
                }
            write_json(saved, row)
            limit[0] -= 1
        if row["source_sha256"] != group["sha256"] or row["image_id"] != group["image_id"]:
            raise ValueError("Checkpoint mismatch")
        output.append(row)
        if len(output) % 5 == 0 or len(output) == len(groups):
            print(
                f"{checkpoint.name} {len(output)}/{len(groups)} images; {sum(r['timing']['candidate_seconds'] for r in output):.1f}s primary+RF",
                flush=True,
            )
    return output


def fit_head(rows, ann):
    data = json.loads(ann.read_text())
    mapping = coco_mapping(data["categories"])
    recs = [record(r, "pool") for r in rows]
    y, types = official_training_targets(recs, ann, mapping)
    x = np.concatenate([features(r["pools"]["pool"], r["pools"]["candidate_raw"]) for r in rows])
    assert len(x) == len(y)
    mask = y >= 0
    return fit(x[mask], y[mask]), types


def admitted(rows, head, rule, feature_cache=None):
    result = []
    for i, r in enumerate(rows):
        pool = r["pools"]["pool"]
        ranks = np.array([p["score"] for p in pool])
        if rule["weight"] and len(ranks):
            x = (
                feature_cache[i]
                if feature_cache is not None
                else features(pool, r["pools"]["candidate_raw"])
            )
            ranks = sigmoid((1 - rule["weight"]) * logit(ranks) + rule["weight"] * predict(x, head))
        selected = [
            dict(
                p, bulk_admission_rank=float(score), bulk_rank_type="research_rank_not_probability"
            )
            for p, score in zip(pool, ranks, strict=True)
            if score >= rule["threshold"]
        ]
        result.append(dict(record(r, "pool"), predictions=selected))
    return result


def gate(base, candidate):
    result = prior.gate(base, candidate)
    a = base["fixed_score"]["by_area"]["all"]
    b = candidate["fixed_score"]["by_area"]["all"]
    result["checks"].pop("two_additional_tp")
    result["checks"]["five_additional_tp"] = b["tp"] >= a["tp"] + 5
    result["passed"] = all(result["checks"].values())
    return result


def choose(rows, ann, head):
    base = [record(r, "baseline") for r in rows]
    bm = previous.measure(ann, base, 0.0)
    candidates = []
    feature_cache = [features(r["pools"]["pool"], r["pools"]["candidate_raw"]) for r in rows]
    for weight in (0.0, *WEIGHTS):
        for threshold in THRESHOLDS:
            rule = {"weight": weight, "threshold": threshold}
            metrics = previous.measure(ann, admitted(rows, head, rule, feature_cache), 0.0)
            candidates.append({"rule": rule, "metrics": metrics, "gate": gate(bm, metrics)})

    def key(c):
        return (
            c["gate"]["passed"],
            c["metrics"]["fixed_score"]["by_area"]["all"]["f1"],
            c["metrics"]["metrics"]["AP"],
            -c["rule"]["weight"],
            c["rule"]["threshold"],
        )

    return {
        "candidate": max((c for c in candidates if c["rule"]["weight"] > 0), key=key)["rule"],
        "control": max((c for c in candidates if c["rule"]["weight"] == 0), key=key)["rule"],
    }, candidates


def describe(rows, ann, head, choice):
    records = {
        "baseline": [record(r, "baseline") for r in rows],
        **{k: admitted(rows, head, rule) for k, rule in choice.items()},
    }
    metrics = {k: previous.measure(ann, v, 0.0) for k, v in records.items()}
    b, bc, br = counts(ann, records["baseline"], 0.0)
    c, cc, cr = counts(ann, records["candidate"], 0.0)
    return {
        "metrics": metrics,
        "gate": gate(metrics["baseline"], metrics["candidate"]),
        "control_gate": gate(metrics["baseline"], metrics["control"]),
        "ceilings": {
            k: proposal_ceiling(ann, [record(r, k) for r in rows])
            for k in ("baseline_raw", "rt_raw", "candidate_raw", "pool")
        },
        "paired_intervals": paired_bootstrap(b, c, seed=SEED),
        "image_counts": {
            str(i): {"baseline": b[i].tolist(), "candidate": c[i].tolist()} for i in sorted(b)
        },
        "category_counts": {
            k: {
                "baseline": bc.get(k, np.zeros(3, dtype=int)).tolist(),
                "candidate": cc.get(k, np.zeros(3, dtype=int)).tolist(),
            }
            for k in sorted(set(bc) | set(cc))
        },
        "score_match_diagnostics": {"baseline": br, "candidate": cr},
        "raw_proposals": sum(len(r["pools"]["candidate_raw"]) for r in rows),
        "fused_pool": sum(len(r["pools"]["pool"]) for r in rows),
        "runtime": {
            k: {
                "total": sum(r["timing"][k] for r in rows),
                "median": float(np.median([r["timing"][k] for r in rows])),
                "p95": float(np.percentile([r["timing"][k] for r in rows], 95)),
            }
            for k in (
                "baseline_seconds",
                "candidate_seconds",
                "baseline_passes",
                "candidate_passes",
            )
        },
    }


def protocol(captures, models, device, threads, hybrid_scope, hybrid_device):
    return {
        "schema": "visual-bulk-multisource-primary-v1",
        "selection_sha256": digest(captures / "selection.json"),
        "annotations_sha256": digest(captures / "annotations.json"),
        "software_sha256": digest(__file__),
        "hybrid_software_sha256": digest(BASE / "scripts/evaluate_bulk_hybrid.py"),
        "native_smoke_software_sha256": digest(BASE / "scripts/smoke_bulk_native.py"),
        "device": device,
        "threads": threads,
        "hybrid_scope": hybrid_scope,
        "hybrid_device": hybrid_device,
        "hybrid_split_sizes": {
            "full": {"validation": 96, "test": 128},
            "bounded": {"validation": 32, "test": 48},
        },
        "hybrid_smoke_rule": "If full native smoke completes on MPS <=30s, full scope; otherwise measured CPU/MPS successful smoke => bounded. No choice from quality metrics.",
        "model_pins": model_pins(models),
        "floor": FLOOR,
        "fine_side": FINE_SIDE,
        "fine_budget": FINE_BUDGET,
        "features": list(FEATURES),
        "weights": list(WEIGHTS),
        "thresholds": list(THRESHOLDS),
        "gate": "5 additional TP; nondecreasing precision/recall/small recall/AP; train/validation only; held-out unchanged; no production activation",
        "scope": "actual primary localization multiple sources; separately evaluate full downstream hybrid before any deployment",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--captures", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--max-new-images", type=int, default=544)
    p.add_argument("--storage-reserve-gib", type=int, default=15)
    p.add_argument("--max-seconds", type=int, default=21600)
    p.add_argument("--hybrid-scope", choices=("full", "bounded", "smoke"), default="smoke")
    p.add_argument("--hybrid-device", choices=("mps", "cpu", "smoke"), default="smoke")
    args = p.parse_args()
    if (
        digest(args.val) != prior.SHARD_HASHES["val"]
        or digest(args.annotations) != prior.ANNOTATION_SHA
    ):
        raise ValueError("Public input hashes differ")
    if args.prepare_only:
        prepare(args.val, args.annotations, args.captures)
        return
    if (
        args.max_new_images < 1
        or args.storage_reserve_gib < 15
        or args.threads < 1
        or args.threads > 4
    ):
        raise ValueError("Invalid bounded research resource limit")
    if args.out is None or args.models is None:
        p.error("--out/--models required")
    sel = json.loads((args.captures / "selection.json").read_text())
    ann = args.captures / "annotations.json"
    data = json.loads(args.annotations.read_text())
    assert prior.annotation_subset(data, sel) == json.loads(ann.read_text())
    del data
    gc.collect()
    frozen = protocol(
        args.captures, args.models, args.device, args.threads, args.hybrid_scope, args.hybrid_device
    )
    path = args.out / "frozen-protocol.json"
    if path.exists() and json.loads(path.read_text()) != frozen:
        raise ValueError("Frozen protocol differs")
    write_json(path, frozen)
    print("Frozen native primary protocol before inference", digest(path), flush=True)
    engine = Engine(
        Settings(
            models=args.models, device=args.device, threads=args.threads, tokens={"pilot": "x" * 32}
        )
    )
    rf = NativeRF(args.models / "rf-detr-large", args.device)
    limit = [args.max_new_images]
    deadline = time.monotonic() + args.max_seconds if args.max_seconds > 0 else time.monotonic()
    head = None
    choice = None
    report = {
        "enabled_in_production": False,
        "protocol_sha256": digest(path),
        "scope": "Native primary multi-source proposal/admission; full hybrid separate",
    }
    for split, groups in sel["splits"].items():
        rows = capture(
            groups,
            args.captures,
            engine,
            rf,
            args.out / "checkpoint" / split,
            limit,
            args.storage_reserve_gib,
            deadline,
        )
        if rows is None:
            print("Checkpoint limit reached; no incomplete metrics", flush=True)
            return
        write_json(args.out / f"{split}-rows.json", rows)
        if split == "train":
            head, types = fit_head(rows, ann)
            hp = args.out / "head.json"
            value = {k: v.tolist() for k, v in head.items()}
            if hp.exists() and json.loads(hp.read_text()) != value:
                raise ValueError("Frozen head differs")
            write_json(hp, value)
            report["training_target_types"] = types
            print("Actual training target counts", types, flush=True)
        elif split == "validation":
            choice, candidates = choose(rows, ann, head)
            write_json(args.out / "validation-candidates.json", candidates)
            cp = args.out / "frozen-choice.json"
            value = {
                "choice": choice,
                "head_sha256": digest(args.out / "head.json"),
                "protocol_sha256": digest(path),
            }
            if cp.exists() and json.loads(cp.read_text()) != value:
                raise ValueError("Frozen validation choice differs")
            write_json(cp, value)
            print("Frozen choice BEFORE test inference", choice, digest(cp), flush=True)
            report[split] = describe(rows, ann, head, choice)
            write_json(args.out / "validation-report.json", report[split])
        else:
            report[split] = describe(rows, ann, head, choice)
        del rows
        gc.collect()
    report["both_gates_passed"] = all(report[s]["gate"]["passed"] for s in ("validation", "test"))
    report["choice_sha256"] = digest(args.out / "frozen-choice.json")
    report["peak_rss_bytes"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin"
        else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    )
    write_json(args.out / "report.json", report)
    print("Full bulk primary trial complete", report["both_gates_passed"], flush=True)


if __name__ == "__main__":
    main()
