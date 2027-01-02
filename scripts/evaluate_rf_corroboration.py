"""Independent RF corroboration of actual hidden production boxes; research-only."""

import argparse
import gc
import hashlib
import io
import json
import random
import resource
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import evaluate_adaptive_proposals as prior
from scripts import evaluate_rf_detr as rf_model
from scripts import train_multiview_admission as previous
from scripts.analyze_integrated_visibility import official_matches
from scripts.analyze_proposal_verifier import counts, paired_bootstrap
from scripts.evaluate_official import coco_mapping
from scripts.train_proposal_verifier import fit
from scripts.train_region_probe import digest, fingerprint, write_json
from visual_core import engine
from visual_core import rf_corroboration_research as policy
from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.media import image_rgb
from visual_core.model_registry import DEFAULT_MODELS, MODELS, verify
from visual_web import visualization
from visual_web.visualization import default_visible

SEED = 20270108
SIZES = {"train": 32, "validation": 16, "test": 24}
BASE = Path(__file__).resolve().parents[1]
OLD = BASE / "docs/benchmarks/multiview-admission"
INTEGRATED = BASE / "docs/benchmarks/integrated-multiview/selection.json"


def select_images(metadata, annotation_data):
    docs = BASE / "docs/benchmarks"
    excluded, hashes, fingerprints, references = prior.prior_references(docs)
    for path in (
        docs / "proposal-verifier-selection.json",
        docs / "adaptive-proposals/selection.json",
        docs / "complementary-dino/selection.json",
        OLD / "selection.json",
        BASE / "docs/benchmarks/integrated-multiview/selection.json",
    ):
        data = json.loads(path.read_text())
        references[str(path.relative_to(docs))] = digest(path)
        excluded.update(data["excluded_image_ids"])
        for split in data["splits"].values():
            for row in split:
                excluded.add(row["image_id"])
                hashes.add(row["sha256"])
                fingerprints.add(int(row["dhash"], 16))
    valid = {row["id"]: row for row in annotation_data["images"]}
    for row in metadata:
        if row["image_id"] in excluded:
            hashes.add(row["sha256"])
            fingerprints.add(row["dhash"])
    historic = set(fingerprints)
    exclusions = sorted(excluded)
    order = [
        i
        for i, row in enumerate(metadata)
        if row["image_id"] in valid and row["image_id"] not in excluded
    ]
    random.Random(SEED).shuffle(order)
    selected, splits = [], {}
    cursor = 0
    for split, count in SIZES.items():
        rows = []
        while len(rows) < count and cursor < len(order):
            i = order[cursor]
            cursor += 1
            row = metadata[i]
            image_id, sha, dhash = row["image_id"], row["sha256"], row["dhash"]
            if image_id in excluded or sha in hashes:
                continue
            if row["size"] != (valid[image_id]["width"], valid[image_id]["height"]):
                raise ValueError("Unexpected official image dimensions")
            if any((dhash ^ old).bit_count() <= 4 for old in fingerprints):
                continue
            excluded.add(image_id)
            hashes.add(sha)
            fingerprints.add(dhash)
            selected.append(dhash)
            rows.append(
                {
                    "row": i,
                    "image_id": image_id,
                    "sha256": sha,
                    "dhash": f"{dhash:016x}",
                }
            )
        if len(rows) != count:
            raise ValueError(f"Insufficient disjoint {split} images")
        splits[split] = rows
    return {
        "schema": "visual-integrated-multiview-v1",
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

    if captures.exists() and any(captures.iterdir()):
        raise ValueError("Use an empty capture directory")
    parquet = pq.ParquetFile(val)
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
    data = json.loads(annotations.read_text())
    selection = select_images(metadata, data)
    write_json(captures / "selection.json", selection)
    write_json(captures / "annotations.json", prior.annotation_subset(data, selection))
    del data
    selected = {r["image_id"]: r for rows in selection["splits"].values() for r in rows}
    for batch in parquet.iter_batches(
        batch_size=24, columns=["image_id", "image"], use_threads=False
    ):
        for row in batch.to_pylist():
            group = selected.pop(row["image_id"], None)
            if group is None:
                continue
            raw = row["image"]["bytes"]
            if hashlib.sha256(raw).hexdigest() != group["sha256"]:
                raise ValueError("Frozen capture changed")
            (captures / f"{group['image_id']}.image").write_bytes(raw)
    if selected:
        raise ValueError("Missing selected source captures")
    print(
        "Prepared frozen source captures",
        digest(captures / "selection.json"),
        flush=True,
    )


def protocol(captures, native, rf_manifest, threads):
    return {
        "schema": "visual-independent-rf-corroboration-v1",
        "selection_sha256": digest(captures / "selection.json"),
        "annotations_sha256": digest(captures / "annotations.json"),
        "previous_integrated_selection_sha256": digest(INTEGRATED),
        "software": {
            "script": digest(__file__),
            "policy": digest(policy.__file__),
            "engine": digest(engine.__file__),
            "rf_native": digest(rf_model.__file__),
            "visibility": digest(visualization.__file__),
        },
        "native_model_manifests": native,
        "rf_manifest": rf_manifest,
        "features": list(policy.FEATURES),
        "minimum_same_class_iou": policy.MIN_IOU,
        "minimum_RF_score": policy.MIN_RF_SCORE,
        "direct_RF_thresholds": list(policy.DIRECT_RF_CUTS),
        "learned_rank_thresholds": list(policy.RANK_CUTS),
        "raw_control_thresholds": list(policy.RAW_CUTS),
        "threads": threads,
        "candidate": "only existing default-hidden mapped native primary rows; actual same-class RF geometry, no stronger competing RF geometry or marked edge/semantic contradiction, no score or geometry changes; no person embeddings",
        "training": "official COCO emitted actual matched/unmatched hidden rows; group disjoint; regularized logistic head",
        "validation": "gate then F1 then AP then direct rule then higher threshold; select learned/direct separately; strongest gate-passing rule on validation; no post-test changes; raw control never deployable",
        "gate": "default-visible >=2 additional TP and no lower precision/recall/small recall/AP; all emitted scores/classes/boxes invariant and prior visible row set preserved; both validation/test required",
        "scope": "mandatory RT-DETR + SigLIP actual Engine.analyze and independently native RF-DETR global; optional model stages missing, no production activation",
    }


def verified_models(models, rf_path):
    manifests = {}
    for key in DEFAULT_MODELS:
        path = models / MODELS[key][0].split("/")[-1] / "visual-manifest.json"
        if path.is_file():
            verify(models, key)
            manifests[key] = digest(path)
        else:
            manifests[key] = None
    if {k for k, v in manifests.items() if v is not None} != {
        "detector",
        "semantic",
    }:
        raise ValueError("Fixed mandatory model scope differs")
    rf_manifest = json.loads((OLD / "rf-detr/model-manifest.json").read_text())
    if (
        rf_manifest["source"] != rf_model.MODEL
        or rf_manifest["revision"] != rf_model.REVISION
        or any(digest(rf_path / k) != v for k, v in rf_manifest["sha256"].items())
    ):
        raise ValueError("Native RF model revision/checksums differ")
    return manifests, rf_manifest


def capture(captures, groups, baseline, rf, checkpoint):
    rows = []
    for i, group in enumerate(groups, 1):
        path = captures / f"{group['image_id']}.image"
        if digest(path) != group["sha256"]:
            raise ValueError("Capture bytes differ")
        saved = checkpoint / f"{group['image_id']}.json"
        if saved.is_file():
            row = json.loads(saved.read_text())
            if row["source_sha256"] != group["sha256"]:
                raise ValueError("Checkpoint capture differs")
        else:
            t = time.perf_counter()
            output = baseline.analyze(path, ".jpg", Options())
            elapsed = time.perf_counter() - t
            detail = output["analysis"]["frames"][0]
            if (
                detail.get("generative_status") != "missing_model"
                or detail["source_specialization"]["status"] != "baseline_fallback"
            ):
                raise ValueError("Optional stages unexpectedly installed")
            t = time.perf_counter()
            with image_rgb(path.read_bytes(), baseline.settings.max_pixels) as image:
                witnesses, unmapped = rf.detect(image)
                if list(image.size) != detail["size"]:
                    raise ValueError("Native model image decode differs")
            row = {
                "image_id": group["image_id"],
                "source_sha256": group["sha256"],
                "baseline": {
                    "predictions": output["predictions"],
                    "analysis": detail,
                    "embedding_sha256": hashlib.sha256(
                        output["embedding"].tobytes()
                    ).hexdigest(),
                    "regions": [
                        {
                            "index": int(idx),
                            "sha256": hashlib.sha256(vec.tobytes()).hexdigest(),
                        }
                        for idx, vec in output["regions"]
                    ],
                    "seconds": elapsed,
                },
                "rf": witnesses,
                "rf_unmapped": unmapped,
                "rf_seconds": time.perf_counter() - t,
            }
            write_json(saved, row)
        rows.append(row)
        print(
            f"{i}/{len(groups)} image groups, total {sum(r['baseline']['seconds'] + r['rf_seconds'] for r in rows):.1f}s",
            flush=True,
        )
    return rows


def fit_head(rows, ann):
    _, observed = official_matches(rows, ann, "baseline", False)
    rf = {r["image_id"]: r["rf"] for r in rows}
    training = [
        (policy.feature(p, rf[i]), int(target != 0))
        for i, p, target in observed
        if policy.eligible(p)
    ]
    x = np.asarray([r[0] for r in training])
    y = np.asarray([r[1] for r in training])
    head = fit(x, y)
    return head, {
        "eligible_hidden_rows": len(y),
        "matched": int(y.sum()),
        "unmatched": int(len(y) - y.sum()),
        "image_groups": len(rows),
    }


def visible_projection(rows, ann, rule=None, head=None):
    data = json.loads(ann.read_text())
    mapping = coco_mapping(data["categories"])
    sizes = {r["id"]: (r["width"], r["height"]) for r in data["images"]}
    result = []
    outside = Counter()
    for row in rows:
        w, h = sizes[row["image_id"]]
        if row["baseline"]["analysis"]["size"] != [w, h]:
            raise ValueError("Decoded image size differs")
        original = row["baseline"]["predictions"]
        out = (
            original
            if rule is None or rule["kind"] == "raw_control"
            else policy.promote(original, row["rf"], rule, head)
        )
        if len(out) != len(original):
            raise ValueError("No candidate may add/delete boxes")
        for a, b in zip(original, out, strict=True):
            if any(
                a.get(k) != b.get(k)
                for k in ("box", "category", "score", "score_type", "uncertain", "kind")
            ) or (default_visible(a) and not default_visible(b)):
                raise ValueError(
                    "Native score/class/geometry or existing visibility changed"
                )
        keep = []
        for p in out:
            if p.get("kind") != "object" or p.get("box") is None:
                continue
            visible = default_visible(p)
            if (
                rule is not None
                and rule["kind"] == "raw_control"
                and policy.eligible(p)
            ):
                margin = (p.get("crop_evidence") or {}).get("raw_similarity_margin")
                visible = visible or (
                    p["score"] >= rule["threshold"]
                    and not p.get("edge_truncated")
                    and not p.get("competing_labels")
                    and p.get("evidence_level") != "contradicted"
                    and not (margin is not None and margin <= -0.08)
                )
            if not visible:
                continue
            if p["category"] not in mapping:
                outside[p["category"]] += 1
                continue
            keep.append(p)
        result.append(
            {"image_id": row["image_id"], "width": w, "height": h, "predictions": keep}
        )
    return result, dict(outside)


def choose(rows, ann, head):
    base, _ = visible_projection(rows, ann)
    base_metric = previous.measure(ann, base, 0.0)
    candidates = []
    for kind, thresholds in (
        ("direct", policy.DIRECT_RF_CUTS),
        ("learned", policy.RANK_CUTS),
        ("raw_control", policy.RAW_CUTS),
    ):
        for threshold in thresholds:
            rule = {"kind": kind, "threshold": threshold}
            records, _ = visible_projection(rows, ann, rule, head)
            metrics = previous.measure(ann, records, 0.0)
            candidates.append(
                {
                    "rule": rule,
                    "metrics": metrics,
                    "gate": prior.gate(base_metric, metrics),
                }
            )

    def key(c):
        return (
            c["gate"]["passed"],
            c["metrics"]["fixed_score"]["by_area"]["all"]["f1"],
            c["metrics"]["metrics"]["AP"],
            c["rule"]["kind"] == "direct",
            c["rule"]["threshold"],
        )

    by_kind = {
        k: max((x for x in candidates if x["rule"]["kind"] == k), key=key)
        for k in ("direct", "learned", "raw_control")
    }
    selected = max((by_kind["direct"], by_kind["learned"]), key=key)
    return {
        "candidate": selected["rule"],
        **{k: v["rule"] for k, v in by_kind.items()},
    }, candidates


def describe(rows, ann, head, choices):
    metrics = {}
    projections = {}
    outside = {}
    for key, rule in {"baseline": None, **choices}.items():
        projections[key], outside[key] = visible_projection(rows, ann, rule, head)
        metrics[key] = previous.measure(ann, projections[key], 0.0)
    base, bc, br = counts(ann, projections["baseline"], 0.0)
    c, cc, cr = counts(ann, projections["candidate"], 0.0)
    data = json.loads(ann.read_text())
    mapping = coco_mapping(data["categories"])
    sizes = {r["id"]: (r["width"], r["height"]) for r in data["images"]}
    emitted = [
        {
            "image_id": r["image_id"],
            "width": sizes[r["image_id"]][0],
            "height": sizes[r["image_id"]][1],
            "predictions": [
                p
                for p in r["baseline"]["predictions"]
                if p.get("kind") == "object"
                and p.get("box") is not None
                and p["category"] in mapping
            ],
        }
        for r in rows
    ]
    return {
        "metrics": metrics,
        "gate": prior.gate(metrics["baseline"], metrics["candidate"]),
        "control_gates": {
            k: prior.gate(metrics["baseline"], metrics[k])
            for k in ("direct", "learned", "raw_control")
        },
        "emitted_invariant_metrics": previous.measure(ann, emitted, 0.0),
        "unmapped_visible": outside,
        "paired_intervals": paired_bootstrap(base, c, seed=SEED),
        "image_counts": {
            str(i): {"baseline": base[i].tolist(), "candidate": c[i].tolist()}
            for i in sorted(base)
        },
        "category_counts": {
            k: {
                "baseline": bc.get(k, np.zeros(3, dtype=int)).tolist(),
                "candidate": cc.get(k, np.zeros(3, dtype=int)).tolist(),
            }
            for k in sorted(set(bc) | set(cc))
        },
        "score_match_diagnostics": {"baseline": br, "candidate": cr},
        "runtime": {
            k: {
                "median_seconds": float(np.median(v)),
                "p95_seconds": float(np.percentile(v, 95)),
                "total_seconds": float(sum(v)),
            }
            for k, v in {
                "production": [r["baseline"]["seconds"] for r in rows],
                "RF_extra": [r["rf_seconds"] for r in rows],
                "combined": [r["baseline"]["seconds"] + r["rf_seconds"] for r in rows],
            }.items()
        },
        "RF_unmapped_placeholders": sum(r["rf_unmapped"] for r in rows),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--captures", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--rf-model", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if (
        digest(args.val) != prior.SHARD_HASHES["val"]
        or digest(args.annotations) != prior.ANNOTATION_SHA
    ):
        raise ValueError("Public input hashes differ")
    if args.prepare_only:
        prepare(args.val, args.annotations, args.captures)
        return
    if None in (args.out, args.models, args.rf_model):
        p.error("--out --models and --rf-model required")
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise ValueError("Output must be empty or exact resume")
    sel = json.loads((args.captures / "selection.json").read_text())
    ann = args.captures / "annotations.json"
    full = json.loads(args.annotations.read_text())
    if prior.annotation_subset(full, sel) != json.loads(ann.read_text()):
        raise ValueError("Annotation subset differs")
    del full
    gc.collect()
    native, rf_manifest = verified_models(args.models, args.rf_model)
    rule = protocol(args.captures, native, rf_manifest, args.threads)
    path = args.out / "frozen-protocol.json"
    if path.exists() and json.loads(path.read_text()) != rule:
        raise ValueError("Resume frozen protocol differs")
    write_json(path, rule)
    print(
        "Frozen RF corroboration protocol before any inference",
        digest(path),
        flush=True,
    )
    baseline = Engine(
        Settings(
            models=args.models,
            tokens={"pilot": "x" * 32},
            device="cpu",
            threads=args.threads,
        )
    )
    rf = rf_model.Detector(args.rf_model, args.threads)
    train = capture(
        args.captures,
        sel["splits"]["train"],
        baseline,
        rf,
        args.out / "checkpoint/train",
    )
    write_json(args.out / "train-rows.json", train)
    head, types = fit_head(train, ann)
    del train
    head_json = {k: v.tolist() for k, v in head.items()}
    hp = args.out / "head.json"
    if hp.exists() and json.loads(hp.read_text()) != head_json:
        raise ValueError("Frozen head differs")
    write_json(hp, head_json)
    print("Training actual hidden matched/unmatched", types, flush=True)
    val = capture(
        args.captures,
        sel["splits"]["validation"],
        baseline,
        rf,
        args.out / "checkpoint/validation",
    )
    write_json(args.out / "validation-rows.json", val)
    choice, candidates = choose(val, ann, head)
    write_json(args.out / "validation-candidates.json", candidates)
    cp = args.out / "frozen-choice.json"
    frozen = {
        "choice": choice,
        "head_sha256": digest(hp),
        "protocol_sha256": digest(path),
    }
    if cp.exists() and json.loads(cp.read_text()) != frozen:
        raise ValueError("Frozen validation selection differs")
    write_json(cp, frozen)
    print(
        "Frozen validation choice BEFORE test inference", choice, digest(cp), flush=True
    )
    report = {
        "enabled_in_production": False,
        "protocol_sha256": digest(path),
        "choice_sha256": digest(cp),
        "training_targets": types,
        "scope": "Native RF corroboration of existing hidden boxes through actual mandatory Visual pipeline; full optional hybrid unmeasured",
    }
    report["validation"] = describe(val, ann, head, choice)
    write_json(args.out / "validation-report.json", report["validation"])
    del val
    test = capture(
        args.captures, sel["splits"]["test"], baseline, rf, args.out / "checkpoint/test"
    )
    write_json(args.out / "test-rows.json", test)
    report["test"] = describe(test, ann, head, choice)
    report["both_gates_passed"] = all(
        report[k]["gate"]["passed"] for k in ("validation", "test")
    )
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write_json(args.out / "report.json", report)
    print("Completed gates", report["both_gates_passed"], flush=True)


if __name__ == "__main__":
    main()
