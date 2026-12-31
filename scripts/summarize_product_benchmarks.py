"""Generate compact product cards from checked-in actual evaluation archives only."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def summarize(root):
    sources = {}

    def load(name):
        raw = (root / name).read_bytes()
        sources[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    coco = load("source-specialization-independent-coco-pair.json")
    if coco["complete"] is not True:
        raise ValueError("Incomplete paired COCO evaluation")
    prior = load("source-specialization-independent-event-baseline.json")
    revised = load("source-specialization-independent-event-candidate.json")
    blind = load("source-specialization-blinded-report.json")
    visibility = load("dense-overlay-visibility.json")
    if prior["results"].keys() != revised["results"].keys():
        raise ValueError("Nonmatching event samples")

    def rates(row):
        # F1/FDR are arithmetic summaries of already measured counts, not
        # estimates of unannotated classes or an independent measurement.
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        return {
            **row,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            "false_discovery_rate": fp / (tp + fp) if tp + fp else None,
        }

    def closed(result):
        fixed = result["fixed_score"]
        return {
            "mapped_detection_count": result["mapped_detection_count"],
            "metrics": result["metrics"],
            "fixed_score": {
                "iou": fixed["iou"],
                "score_threshold": fixed["score_threshold"],
                "max_detections": fixed["max_detections"],
                "by_area": {key: rates(row) for key, row in fixed["by_area"].items()},
            },
            "all_emitted": rates(result["all_emitted"]["by_area"]["all"]),
            "occlusion": result["occlusion"],
        }

    events = []
    for name in prior["results"]:
        a, b = prior["results"][name], revised["results"][name]
        tgt = a["selected_match"]["selected_targets"]
        if tgt != b["selected_match"]["selected_targets"]:
            raise ValueError("Nonmatching target counts")
        events.append(
            {
                "photo": name,
                "targets": tgt,
                "baseline_matched": a["selected_match"]["matched"],
                "candidate_matched": b["selected_match"]["matched"],
                "baseline_emitted": a["localized_candidates"],
                "candidate_emitted": b["localized_candidates"],
                "candidate_seconds": revised["timings"][name]["seconds"],
            }
        )
    timings = coco["timings"]
    return {
        "schema": "visual-product-benchmark-cards-v1",
        "sources_sha256": sources,
        "closed": {
            "dataset": "COCO validation, frozen 20-image paired subset",
            "image_count": len(coco["image_ids"]),
            "protocol": coco["protocol"],
            "baseline": closed(coco["baseline"]),
            "candidate": closed(coco["candidate"]),
            "median_seconds": statistics.median(row["seconds"] for row in timings),
            "median_extra_stage_seconds": statistics.median(
                row["extra_stage_seconds"] for row in timings
            ),
            "peak_rss_bytes": coco["provenance"]["peak_rss_bytes"],
            "cpu_threads": coco["provenance"]["cpu_threads"],
        },
        "event": {
            "protocol": revised["protocol"],
            "results": events,
            "blind_protocol": blind["notes"],
            "blind": {key: blind["results"][key] for key in ("baseline", "candidate")},
        },
        "visibility": {
            "protocol": visibility["protocol"],
            "results": {
                key: {"mapped": row["mapped"], "fixed_all_emitted": rates(row["fixed_all_emitted"])}
                for key, row in visibility["results"].items()
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("docs/benchmarks"))
    parser.add_argument(
        "--output", type=Path, default=Path("visual_web/reports/product-benchmarks.json")
    )
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.source), indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
