"""Frozen private integration comparison through the production media entry point.

Actual installed RT-DETR + SigLIP path. Missing optional model stages are
reported, never inferred from mock outputs. No prospective deployment decision.
"""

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
from scripts import train_multiview_admission as previous
from scripts.analyze_proposal_verifier import counts, paired_bootstrap
from scripts.train_region_probe import digest, fingerprint, write_json
from visual_core import engine, multiview_research
from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.model_registry import DEFAULT_MODELS, MODELS, verify
from visual_core.multiview_research import IntegratedMultiviewResearchEngine

SEED = 20270107
SIZES = {"validation": 16, "test": 24}
BASE = Path(__file__).resolve().parents[1]
OLD = BASE / "docs/benchmarks/multiview-admission"
HEAD = OLD / "head.json"


def select_images(metadata, annotation_data):
    docs = BASE / "docs/benchmarks"
    excluded, hashes, fingerprints, references = prior.prior_references(docs)
    for path in (
        docs / "proposal-verifier-selection.json",
        docs / "adaptive-proposals/selection.json",
        docs / "complementary-dino/selection.json",
        OLD / "selection.json",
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
            rows.append({"row": i, "image_id": image_id, "sha256": sha, "dhash": f"{dhash:016x}"})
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
    print("Prepared frozen source captures", digest(captures / "selection.json"), flush=True)


def protocol(captures, model_manifests, threads):
    return {
        "schema": "visual-integrated-multiview-actual-entrypoint-v1",
        "selection_sha256": digest(captures / "selection.json"),
        "annotations_sha256": digest(captures / "annotations.json"),
        "software": {
            "script": digest(__file__),
            "engine": digest(engine.__file__),
            "admission": digest(multiview_research.__file__),
        },
        "frozen_head_sha256": digest(HEAD),
        "prior_choice_sha256": digest(OLD / "frozen-choice.json"),
        "rank_weight": multiview_research.WEIGHT,
        "rank_cutoff": multiview_research.ADMISSION_THRESHOLD,
        "native_score_preserved": True,
        "model_manifests": model_manifests,
        "threads": threads,
        "entry_point": "Engine.analyze(path, '.jpg', Options())",
        "quality_metrics": "all emitted mapped localized rows and exact default-visible subset, native scores, IoU .50, official AP on emitted rows",
        "gate": "both emit-all and default-visible: 2+ extra TP and nondecreasing precision/recall/small recall/AP; default visible evidence must not regress; identical nonlocalized semantics/embedding expected with installed mandatory models",
        "alternating_order": "baseline first for even index, candidate first for odd index; shared identical native model cache; first validation image includes cold startup",
        "missing_optional_policy": "No full hybrid or rare-object claim. No automatic activation regardless of partial-scope findings.",
        "no_new_tuning": True,
    }


def capture(captures, groups, base, candidate, checkpoint):
    result = []
    for i, group in enumerate(groups):
        path = captures / f"{group['image_id']}.image"
        if digest(path) != group["sha256"]:
            raise ValueError("Frozen media bytes differ")
        saved = checkpoint / f"{group['image_id']}.json"
        if saved.is_file():
            row = json.loads(saved.read_text())
            if row["source_sha256"] != group["sha256"]:
                raise ValueError("Checkpoint source differs")
        else:
            row = {"image_id": group["image_id"], "source_sha256": group["sha256"]}
            order = [("baseline", base), ("candidate", candidate)]
            if i % 2:
                order.reverse()
            row["order"] = [key for key, _ in order]
            for name, runner in order:
                started = time.perf_counter()
                events = []
                output = runner.analyze(
                    path, ".jpg", Options(), progress=lambda *args: events.append(args)
                )
                elapsed = time.perf_counter() - started
                details = output["analysis"]["frames"][0]
                if (
                    details.get("generative_status") != "missing_model"
                    or details["source_specialization"]["status"] != "baseline_fallback"
                ):
                    raise ValueError("Expected the frozen mandatory-model configuration only")
                row[name] = {
                    "predictions": output["predictions"],
                    "seconds": elapsed,
                    "analysis": details,
                    "embedding": output["embedding"].tolist(),
                    "regions": [
                        {
                            "index": int(index),
                            "vector_sha256": hashlib.sha256(vector.tobytes()).hexdigest(),
                        }
                        for index, vector in output["regions"]
                    ],
                    "progress": events,
                }
            write_json(saved, row)
        result.append(row)
        print(
            f"{i + 1}/{len(groups)} image groups, cumulative {sum(r[k]['seconds'] for r in result for k in ('baseline', 'candidate')):.1f}s",
            flush=True,
        )
    return result


def projection(rows, annotations, visible):
    from scripts.evaluate_official import coco_mapping
    from visual_web.visualization import visible_localized

    data = json.loads(annotations.read_text())
    known = coco_mapping(data["categories"])
    sizes = {r["id"]: (r["width"], r["height"]) for r in data["images"]}
    result = {}
    outside = {}
    for key in ("baseline", "candidate"):
        mapped = []
        unmapped = Counter()
        for row in rows:
            w, h = sizes[row["image_id"]]
            actual = row[key]["analysis"]["size"]
            if actual != [w, h]:
                raise ValueError(
                    "Actual decoded production dimensions differ from official annotations"
                )
            objects = [
                r
                for r in row[key]["predictions"]
                if r.get("kind") == "object" and r.get("box") is not None
            ]
            if visible:
                objects = visible_localized(objects)
            unmapped.update(r["category"] for r in objects if r["category"] not in known)
            mapped.append(
                {
                    "image_id": row["image_id"],
                    "width": w,
                    "height": h,
                    "predictions": [r for r in objects if r["category"] in known],
                }
            )
        result[key] = mapped
        outside[key] = dict(unmapped)
    return result, outside


def summarize(rows, annotations):
    result = {}
    for view, visible in (("emitted", False), ("default_visible", True)):
        mapped, outside = projection(rows, annotations, visible)
        metrics = {k: previous.measure(annotations, v, 0.0) for k, v in mapped.items()}
        b, bc, br = counts(annotations, mapped["baseline"], 0.0)
        c, cc, cr = counts(annotations, mapped["candidate"], 0.0)
        result[view] = {
            "metrics": metrics,
            "gate": prior.gate(metrics["baseline"], metrics["candidate"]),
            "unmapped_localized": outside,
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
        }
    semantics_equal = sum(
        [p for p in r["baseline"]["predictions"] if p.get("box") is None]
        == [p for p in r["candidate"]["predictions"] if p.get("box") is None]
        for r in rows
    )
    embeddings_equal = sum(
        np.allclose(r["baseline"]["embedding"], r["candidate"]["embedding"], rtol=1e-6, atol=1e-7)
        for r in rows
    )
    result["downstream_invariants"] = {
        "images": len(rows),
        "identical_nonlocalized_semantics": semantics_equal,
        "identical_global_embeddings": embeddings_equal,
    }
    result["runtime"] = {
        k: {
            "sum_seconds": sum(r[k]["seconds"] for r in rows),
            "median_seconds": float(np.median([r[k]["seconds"] for r in rows])),
            "p95_seconds": float(np.percentile([r[k]["seconds"] for r in rows], 95)),
            "detector_passes": sum(r[k]["analysis"]["detector_passes"] for r in rows),
            "region_embeddings": sum(len(r[k]["regions"]) for r in rows),
        }
        for k in ("baseline", "candidate")
    }
    result["passed"] = bool(
        all(result[k]["gate"]["passed"] for k in ("emitted", "default_visible"))
        and semantics_equal == len(rows)
        and embeddings_equal == len(rows)
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--captures", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (
        digest(args.val) != prior.SHARD_HASHES["val"]
        or digest(args.annotations) != prior.ANNOTATION_SHA
    ):
        raise ValueError("Unverified dataset revision")
    if args.prepare_only:
        prepare(args.val, args.annotations, args.captures)
        return
    if args.out is None or args.models is None:
        p.error("--out and --models are required")
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        raise ValueError("Output must be empty unless resuming exact frozen trial")
    selection = json.loads((args.captures / "selection.json").read_text())
    data = json.loads(args.annotations.read_text())
    if prior.annotation_subset(data, selection) != json.loads(
        (args.captures / "annotations.json").read_text()
    ):
        raise ValueError("Annotation subset changed")
    del data
    gc.collect()
    manifests = {}
    for key in DEFAULT_MODELS:
        path = args.models / MODELS[key][0].split("/")[-1] / "visual-manifest.json"
        if path.is_file():
            verify(args.models, key)
            manifests[key] = digest(path)
        else:
            manifests[key] = None
    if set(k for k, v in manifests.items() if v is not None) != {"detector", "semantic"}:
        raise ValueError("This fixed experiment requires the mandatory two-model installed subset")
    frozen = protocol(args.captures, manifests, args.threads)
    rule = args.out / "frozen-protocol.json"
    if rule.exists() and json.loads(rule.read_text()) != frozen:
        raise ValueError("Resume protocol differs")
    write_json(rule, frozen)
    print("Frozen actual-engine protocol before model inference", digest(rule), flush=True)
    options = Settings(
        models=args.models, tokens={"pilot": "x" * 32}, threads=args.threads, device="cpu"
    )
    base, candidate = Engine(options), IntegratedMultiviewResearchEngine(options, HEAD)
    # Sequential use of one verified native model cache, never duplicated weights.
    candidate.models = base.models
    candidate.category_bank = base.category_bank
    report = {
        "scope": "Actual Engine.analyze mandatory RT-DETR + SigLIP path, no full optional hybrid",
        "enabled_in_production": False,
        "protocol_sha256": digest(rule),
    }
    for split, groups in selection["splits"].items():
        rows = capture(args.captures, groups, base, candidate, args.out / "checkpoint" / split)
        write_json(args.out / f"{split}-rows.json", rows)
        report[split] = summarize(rows, args.captures / "annotations.json")
        write_json(args.out / f"{split}-report.json", report[split])
        print(split, report[split]["passed"], flush=True)
    report["both_gates_passed"] = all(report[s]["passed"] for s in SIZES)
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write_json(args.out / "report.json", report)


if __name__ == "__main__":
    main()
