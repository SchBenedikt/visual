"""Frozen native RF-DETR-Large proposal replacement comparison, research only.

Official checkpoint, safetensors-only; compare standalone stronger native
proposal source, not a score-boosted union. Validation chooses the operating
point and view plan before test inference. Paired RT-DETR baseline is recorded
by train_multiview_admission on the exact same frozen captures.
"""

import argparse
import hashlib
import io
import json
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import evaluate_adaptive_proposals as prior
from scripts import train_multiview_admission as study
from scripts.analyze_proposal_verifier import counts, paired_bootstrap, proposal_ceiling
from scripts.train_region_probe import digest, write_json
from visual_core.source_specialization import COCO_NAMES
from visual_core.taxonomy import object_id
from visual_core.tiling import fuse, remap

MODEL = "Roboflow/rf-detr-large"
REVISION = "f62f7dd5252b61097cbace33886045816dadbde9"
WEIGHT_SHA = "1ec604598aea748627eb5755a9989f3c80839fc7fb977a91bfba107ee76fcd7d"
THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
VIEWS = ("rf_global", "rf_uniform")
LABELS = {label.casefold(): object_id(label) for label in COCO_NAMES}


def protocol(captures):
    return {
        "schema": "visual-rfdetr-comparison-v1",
        "model": MODEL,
        "revision": REVISION,
        "safetensors_sha256": WEIGHT_SHA,
        "software_sha256": digest(__file__),
        "selection_sha256": digest(captures / "selection.json"),
        "annotations_sha256": digest(captures / "annotations.json"),
        "views": list(VIEWS),
        "thresholds": list(THRESHOLDS),
        "floor": study.FLOOR,
        "baseline_threshold": study.BASE_THRESHOLD,
        "selection_rule": "validation gate then F1 then AP then global preference",
        "gate": "additional two TP, nondecreasing precision, recall, small recall and AP; fail closed",
        "scope": "same frozen 24 validation and 40 held-out groups as multiview trial; frozen before its validation or test results; no test-driven selection",
    }


def normalize(result, model, image):
    rows = []
    unmapped = 0
    for score, label, box in zip(result["scores"], result["labels"], result["boxes"], strict=True):
        name = model.config.id2label[int(label)].strip().casefold()
        if name not in LABELS:
            # Native model may include COCO placeholder categories. Never map
            # an unknown label to a known class just to improve official scores.
            unmapped += 1
            continue
        coords = np.clip(
            box.cpu().numpy() / [image.width, image.height, image.width, image.height], 0, 1
        ).tolist()
        if coords[2] <= coords[0] or coords[3] <= coords[1]:
            continue
        rows.append(
            {
                "kind": "object",
                "category": LABELS[name],
                "score": float(score),
                "box": coords,
                "source": "global",
                "score_type": "detector_score",
                "uncertain": float(score) < 0.75,
            }
        )
    return rows, unmapped


class Detector:
    def __init__(self, path, threads):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        torch.set_num_threads(threads)
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForObjectDetection.from_pretrained(
            path, local_files_only=True, use_safetensors=True, trust_remote_code=False
        ).eval()

    def detect(self, image):
        inputs = self.processor(images=image, return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model(**inputs)
        result = self.processor.post_process_object_detection(
            out, threshold=study.FLOOR, target_sizes=[(image.height, image.width)]
        )[0]
        return normalize(result, self.model, image)


def capture(detector, captures, groups, checkpoint):
    data = {k: [] for k in ("rf_global", "rf_uniform_raw", "rf_uniform")}
    times = []
    for i, group in enumerate(groups, 1):
        raw = (captures / f"{group['image_id']}.image").read_bytes()
        if hashlib.sha256(raw).hexdigest() != group["sha256"]:
            raise ValueError("Frozen source capture changed")
        saved = checkpoint / f"{group['image_id']}.json"
        if saved.is_file():
            rec = json.loads(saved.read_text())
            if rec["source_sha256"] != group["sha256"]:
                raise ValueError("Checkpoint image changed")
        else:
            with Image.open(io.BytesIO(raw)) as im, im.convert("RGB") as image:
                start = time.perf_counter()
                g, unknown = detector.detect(image)
                base_time = time.perf_counter() - start
                tiles = prior.uniform_plan(image, g)
                raw_rows = g.copy()
                for tile in tiles:
                    with image.crop(tile.bounds()) as crop:
                        new, unmapped = detector.detect(crop)
                        raw_rows.extend(remap(r, tile, *image.size) for r in new)
                        unknown += unmapped
                pools = {
                    "rf_global": g,
                    "rf_uniform_raw": raw_rows,
                    "rf_uniform": fuse(raw_rows) if tiles else raw_rows,
                }
                rec = {
                    "source_sha256": group["sha256"],
                    "rows": {
                        k: {
                            "image_id": group["image_id"],
                            "width": image.width,
                            "height": image.height,
                            "predictions": [study.small_row(r) for r in rows],
                        }
                        for k, rows in pools.items()
                    },
                    "timing": {
                        "image_id": group["image_id"],
                        "global_seconds": base_time,
                        "uniform_seconds": time.perf_counter() - start,
                        "global_passes": 1,
                        "uniform_passes": 1 + len(tiles),
                        "unmapped_placeholders": unknown,
                    },
                }
            write_json(saved, rec)
        if set(rec["rows"]) != set(data) or any(
            row["image_id"] != group["image_id"] for row in rec["rows"].values()
        ):
            raise ValueError("Checkpoint pool alignment differs")
        for k, r in rec["rows"].items():
            data[k].append(r)
        times.append(rec["timing"])
        print(
            f"RF-DETR {i}/{len(groups)}; cumulative {sum(r['uniform_seconds'] for r in times):.1f}s",
            flush=True,
        )
    return data, times


def choose(data, base, annotations):
    baseline = study.measure(annotations, base, study.BASE_THRESHOLD)
    candidates = []
    for view in VIEWS:
        for threshold in THRESHOLDS:
            metrics = study.measure(annotations, data[view], threshold)
            candidates.append(
                {
                    "view": view,
                    "threshold": threshold,
                    "metrics": metrics,
                    "gate": prior.gate(baseline, metrics),
                }
            )
    best = max(
        candidates,
        key=lambda x: (
            x["gate"]["passed"],
            x["metrics"]["fixed_score"]["by_area"]["all"]["f1"],
            x["metrics"]["metrics"]["AP"],
            x["view"] == "rf_global",
        ),
    )
    return {k: best[k] for k in ("view", "threshold")}, candidates


def summarize(data, baseline, raw_baseline, annotations, rule, times):
    records = {
        "baseline": baseline,
        "rf_global": data["rf_global"],
        "rf_uniform": data["rf_uniform"],
        "candidate": data[rule["view"]],
    }
    metrics = {
        k: study.measure(
            annotations, r, rule["threshold"] if k == "candidate" else study.BASE_THRESHOLD
        )
        for k, r in records.items()
    }
    b, bc, br = counts(annotations, baseline, study.BASE_THRESHOLD)
    c, cc, cr = counts(annotations, records["candidate"], rule["threshold"])
    for k, by_image in (("baseline", b), ("candidate", c)):
        expected = metrics[k]["fixed_score"]["by_area"]["all"]
        if np.asarray(list(by_image.values())).sum(axis=0).tolist() != [
            expected[x] for x in ("tp", "fp", "fn")
        ]:
            raise ValueError("Reported counts differ from paired counts")
    return {
        "metrics": metrics,
        "gate": prior.gate(metrics["baseline"], metrics["candidate"]),
        "ceilings": {
            k: proposal_ceiling(annotations, r)
            for k, r in {"baseline": baseline, "baseline_raw": raw_baseline, **data}.items()
        },
        "paired_intervals": paired_bootstrap(b, c, seed=study.SEED),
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
        "runtime": {
            k: {
                "total": float(sum(r[k] for r in times)),
                "median": float(np.median([r[k] for r in times])),
                "p95": float(np.percentile([r[k] for r in times], 95)),
            }
            for k in ("global_seconds", "uniform_seconds", "global_passes", "uniform_passes")
        },
        "unmapped_placeholders": sum(r["unmapped_placeholders"] for r in times),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline-trial", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--freeze-only", action="store_true")
    args = p.parse_args()
    frozen = protocol(args.captures)
    rule_file = args.out / "frozen-protocol.json"
    if args.freeze_only:
        if rule_file.exists():
            raise ValueError("Protocol already frozen")
        write_json(rule_file, frozen)
        print(
            "Frozen RF-DETR protocol BEFORE comparison validation/test",
            digest(rule_file),
            flush=True,
        )
        return
    if args.model is None or args.baseline_trial is None:
        p.error("--model and --baseline-trial required for inference")
    if json.loads(rule_file.read_text()) != frozen:
        raise ValueError("Frozen comparison protocol changed")
    if digest(args.model / "model.safetensors") != WEIGHT_SHA:
        raise ValueError("Unverified official RF-DETR checkpoint")
    if digest(args.baseline_trial / "selection.json") != frozen["selection_sha256"]:
        raise ValueError("Baseline used different frozen sources")
    selection = json.loads((args.captures / "selection.json").read_text())
    ann = args.captures / "annotations.json"
    detector = Detector(args.model, args.threads)
    model_manifest = {
        "source": MODEL,
        "revision": REVISION,
        "license": "Apache-2.0 (official model card and upstream size-specific license table)",
        "sha256": {
            k: digest(args.model / k)
            for k in ("config.json", "preprocessor_config.json", "model.safetensors", "README.md")
        },
    }
    write_json(args.out / "model-manifest.json", model_manifest)
    report = {
        "protocol_sha256": digest(rule_file),
        "model_manifest_sha256": digest(args.out / "model-manifest.json"),
        "baseline_selection_sha256": frozen["selection_sha256"],
        "threads": args.threads,
        "enabled_in_production": False,
        "scope": "Native closed COCO proposal source comparison. No full hybrid or open-vocabulary accuracy claim.",
    }
    choice = None
    for split in ("validation", "test"):
        base = json.loads((args.baseline_trial / f"{split}-rows.json").read_text())
        rows, times = capture(
            detector, args.captures, selection["splits"][split], args.out / f"checkpoint/{split}"
        )
        write_json(args.out / f"{split}-rows.json", rows)
        write_json(args.out / f"{split}-timings.json", times)
        if split == "validation":
            choice, candidates = choose(rows, base["baseline"], ann)
            write_json(args.out / "validation-candidates.json", candidates)
            frozen_choice = {
                "choice": choice,
                "protocol_sha256": digest(rule_file),
                "model_manifest_sha256": report["model_manifest_sha256"],
            }
            path = args.out / "frozen-choice.json"
            if path.exists() and json.loads(path.read_text()) != frozen_choice:
                raise ValueError("Refuse to change frozen test choice")
            write_json(path, frozen_choice)
            print(
                "Frozen RF-DETR validation choice BEFORE test inference",
                choice,
                digest(path),
                flush=True,
            )
        report[split] = summarize(rows, base["baseline"], base["baseline_raw"], ann, choice, times)
    report["choice_sha256"] = digest(args.out / "frozen-choice.json")
    report["both_gates_passed"] = all(report[s]["gate"]["passed"] for s in ("validation", "test"))
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write_json(args.out / "report.json", report)
    print("RF-DETR comparison completed, both gates:", report["both_gates_passed"], flush=True)


if __name__ == "__main__":
    main()
