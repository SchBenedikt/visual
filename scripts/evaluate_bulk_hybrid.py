"""Actual downstream full optional hybrid paired evaluation of frozen bulk primary rows.

Uses archived *native* primary detections at the exact production seam; no
third-party service, no test refit, no simulated optional inference. Primary
inference time is archived separately and does not masquerade as paired wall time.
"""

import argparse
import copy
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from scripts import evaluate_bulk_multisource as primary
from scripts import train_multiview_admission as previous
from scripts.analyze_proposal_verifier import counts, paired_bootstrap
from scripts.evaluate_official import coco_mapping
from scripts.train_region_probe import digest, write_json
from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.model_registry import DEFAULT_MODELS, verify
from visual_web.visualization import visible_localized


class CapturedPrimary(Engine):
    """Private experiment only; source is a verified same-image native inference checkpoint."""

    def __init__(self, settings):
        super().__init__(settings)
        self.current = None
        self.selected = None

    def _primary_detections(self, image, options, report_pass=None):
        row = self.current
        if (
            row is None
            or list(image.size) != [row["width"], row["height"]]
            or not options.detect_people
            or options.detector != "detector"
            or options.tiling != "auto"
            or options.object_threshold is not None
        ):
            raise ValueError("Frozen native checkpoint/options mismatch")
        t = row["timing"]
        passes = t["baseline_passes"] if self.selected is None else t["candidate_passes"]
        if report_pass:
            report_pass(passes)
        rows = row["pools"]["baseline"] if self.selected is None else self.selected
        return (
            copy.deepcopy(rows),
            copy.deepcopy(t["people_regions"]),
            {
                "global_detections": t["global_detections"],
                "pre_merge": t["pre_merge"]
                if self.selected is None
                else len(row["pools"]["candidate_raw"]),
                "passes": passes,
                "tiles": t["uniform_tiles"]
                if self.selected is None
                else t["uniform_tiles"] + t["fine_tiles"],
            },
        )


def capture(split, groups, primary_rows, captures, runner, head, choice, out, limit, deadline):
    records = []
    out.mkdir(parents=True, exist_ok=True)
    for i, (group, row) in enumerate(zip(groups, primary_rows, strict=True)):
        path = captures / f"{group['image_id']}.image"
        saved = out / f"{group['image_id']}.json"
        if group["sha256"] != row["source_sha256"] or digest(path) != group["sha256"]:
            raise ValueError("Frozen input mismatch")
        if saved.is_file():
            record = json.loads(saved.read_text())
        elif limit[0] == 0 or time.monotonic() >= deadline:
            return None
        else:
            primary.valid_disk(out)
            record = {
                "image_id": group["image_id"],
                "source_sha256": group["sha256"],
                "width": row["width"],
                "height": row["height"],
            }
            selected = primary.admitted([row], head, choice)[0]["predictions"]
            runner.current = row
            order = [("baseline", None), ("candidate", selected)]
            order = order if i % 2 == 0 else list(reversed(order))
            for k, selected_rows in order:
                runner.selected = selected_rows
                start = time.perf_counter()
                actual = runner.analyze(path, ".jpg", Options())
                elapsed = time.perf_counter() - start
                detail = actual["analysis"]["frames"][0]
                if (
                    detail["extended_vocabulary"]["status"] != "applied"
                    or detail.get("generative_status") == "missing_model"
                    or detail["source_specialization"]["status"] != "applied"
                ):
                    raise RuntimeError("Not full optional hybrid; fail closed")
                record[k] = {
                    "predictions": actual["predictions"],
                    "analysis": detail,
                    "seconds_downstream": elapsed,
                    "embedding": actual["embedding"].tolist(),
                    "region_indices": [idx for idx, _ in actual["regions"]],
                }
            runner.current = None
            runner.selected = None
            write_json(saved, record)
            limit[0] -= 1
        if record["source_sha256"] != group["sha256"]:
            raise ValueError("Resume record mismatch")
        records.append(record)
        print(
            f"Full optional hybrid {split}: {len(records)}/{len(groups)} paired images", flush=True
        )
    return records


def summary(rows, ann):
    mapping = coco_mapping(json.loads(ann.read_text())["categories"])
    report = {}
    for view in ("emitted", "default_visible"):
        projections = {}
        outside = {}
        for key in ("baseline", "candidate"):
            captures = []
            unknown = {}
            for r in rows:
                items = r[key]["predictions"]
                if view == "default_visible":
                    items = visible_localized(items)
                items = [p for p in items if p.get("kind") == "object" and p.get("box") is not None]
                for p in items:
                    if p["category"] not in mapping:
                        unknown[p["category"]] = unknown.get(p["category"], 0) + 1
                captures.append(
                    {
                        "image_id": r["image_id"],
                        "width": r["width"],
                        "height": r["height"],
                        "predictions": [p for p in items if p["category"] in mapping],
                    }
                )
            projections[key] = captures
            outside[key] = unknown
        metrics = {k: previous.measure(ann, v, 0.0) for k, v in projections.items()}
        b, _, br = counts(ann, projections["baseline"], 0.0)
        c, _, cr = counts(ann, projections["candidate"], 0.0)
        report[view] = {
            "metrics": metrics,
            "gate": primary.gate(metrics["baseline"], metrics["candidate"]),
            "paired_intervals": paired_bootstrap(b, c, seed=primary.SEED),
            "unmapped_localized_category_counts_not_scored": outside,
            "score_match_diagnostics": {"baseline": br, "candidate": cr},
        }
    report["downstream_seconds"] = {
        k: {
            "total": sum(r[k]["seconds_downstream"] for r in rows),
            "median": float(np.median([r[k]["seconds_downstream"] for r in rows])),
            "p95": float(np.percentile([r[k]["seconds_downstream"] for r in rows], 95)),
        }
        for k in ("baseline", "candidate")
    }
    report["consistent_global_embeddings"] = sum(
        np.allclose(r["baseline"]["embedding"], r["candidate"]["embedding"], rtol=1e-5, atol=1e-6)
        for r in rows
    )
    report["images"] = len(rows)
    report["passed"] = all(report[k]["gate"]["passed"] for k in ("emitted", "default_visible"))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu"), required=True)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--max-new-images", type=int, default=224)
    p.add_argument("--max-seconds", type=int, default=21600)
    p.add_argument("--smoke-result", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.threads <= 4 or args.max_new_images < 1:
        raise ValueError("Invalid bounded research resource limit")
    main_protocol = json.loads((args.primary / "frozen-protocol.json").read_text())
    choice = json.loads((args.primary / "frozen-choice.json").read_text())
    sel = json.loads((args.captures / "selection.json").read_text())
    ann = args.captures / "annotations.json"
    if (
        main_protocol["selection_sha256"] != digest(args.captures / "selection.json")
        or main_protocol["annotations_sha256"] != digest(ann)
        or choice["protocol_sha256"] != digest(args.primary / "frozen-protocol.json")
        or choice["head_sha256"] != digest(args.primary / "head.json")
        or main_protocol["hybrid_software_sha256"] != digest(__file__)
    ):
        raise ValueError("Native primary trial provenance mismatch")
    smoke = json.loads(args.smoke_result.read_text())
    if (
        smoke.get("device") != args.device
        or "full_hybrid" not in smoke
        or "sam_mask_smoke" not in smoke
    ):
        raise ValueError("Full native smoke on chosen device required")
    if main_protocol["hybrid_device"] not in ("smoke", args.device):
        raise ValueError("Full hybrid device differs from predeclared research scope")
    scope = main_protocol["hybrid_scope"]
    if scope == "smoke":
        scope = (
            "full"
            if smoke["device"] == "mps" and smoke["full_hybrid"]["seconds"] <= 30
            else "bounded"
        )
    sizes = main_protocol["hybrid_split_sizes"][scope]
    manifests = {k: digest(verify(args.models, k) / "visual-manifest.json") for k in DEFAULT_MODELS}
    frozen = {
        "schema": "visual-bulk-full-hybrid-v1",
        "primary_protocol_sha256": digest(args.primary / "frozen-protocol.json"),
        "primary_choice_sha256": digest(args.primary / "frozen-choice.json"),
        "selection_sha256": digest(args.captures / "selection.json"),
        "software_sha256": digest(__file__),
        "device": args.device,
        "hybrid_scope": scope,
        "smoke_result_sha256": digest(args.smoke_result),
        "hybrid_split_sizes": sizes,
        "threads": args.threads,
        "models": manifests,
        "scope": "Actual full optional default downstream, precomputed native primary detections, SAM separate mask smoke; no universal open-vocabulary claim",
        "gate": "both emitted and actual default-visible official gates on both splits, no production activation",
    }
    fp = args.out / "frozen-protocol.json"
    if fp.exists() and json.loads(fp.read_text()) != frozen:
        raise ValueError("Full hybrid protocol differs")
    write_json(fp, frozen)
    print("Frozen full hybrid protocol before new inference", digest(fp), flush=True)
    runner = CapturedPrimary(
        Settings(
            models=args.models, device=args.device, threads=args.threads, tokens={"pilot": "x" * 32}
        )
    )
    head = {
        k: np.asarray(v) for k, v in json.loads((args.primary / "head.json").read_text()).items()
    }
    limit = [args.max_new_images]
    deadline = time.monotonic() + args.max_seconds if args.max_seconds > 0 else time.monotonic()
    report = {
        "scope": frozen["scope"],
        "enabled_in_production": False,
        "protocol_sha256": digest(fp),
    }
    for split in ("validation", "test"):
        n = sizes[split]
        rows = json.loads((args.primary / f"{split}-rows.json").read_text())[:n]
        actual = capture(
            split,
            sel["splits"][split][:n],
            rows,
            args.captures,
            runner,
            head,
            choice["choice"]["candidate"],
            args.out / "checkpoint" / split,
            limit,
            deadline,
        )
        if actual is None:
            print("Checkpoint limit reached; no incomplete metrics", flush=True)
            return
        write_json(args.out / f"{split}-rows.json", actual)
        report[split] = summary(actual, ann)
        write_json(args.out / f"{split}-report.json", report[split])
    report["both_gates_passed"] = all(report[s]["passed"] for s in ("validation", "test"))
    report["peak_rss_bytes"] = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin"
        else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    )
    write_json(args.out / "report.json", report)
    print("Full hybrid experiment complete", report["both_gates_passed"], flush=True)


if __name__ == "__main__":
    main()
