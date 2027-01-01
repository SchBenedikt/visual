"""Package the actual experimental proposal benchmark as a compact UI report."""

import argparse
import hashlib
import json
from pathlib import Path


def summarize_proposals(root):
    sources = {}

    def load(name):
        raw = (root / name).read_bytes()
        sources[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    report = load("proposal-verifier-report.json")
    analysis = load("proposal-verifier-paired-analysis.json")
    if analysis["report_sha256"] != sources["proposal-verifier-report.json"]:
        raise ValueError("Paired analysis does not match the actual report")
    if len(analysis["images"]) != report["images"]["test"]:
        raise ValueError("Incorrect held-out image count")

    def row(label, result):
        fixed = result["fixed_score"]
        rates = fixed["by_area"]["all"]
        return {
            "label": label,
            "threshold": fixed["score_threshold"],
            **{k: rates[k] for k in ("precision", "recall", "f1", "fdr", "tp", "fp", "fn", "gt")},
            "small_recall": fixed["by_area"]["small"]["recall"],
            "ap50": result["metrics"]["AP50"],
            "ap": result["metrics"]["AP"],
        }

    rows = [
        row("Raw RT-DETR baseline", report["test"]["baseline"]),
        row("Learned proposal verifier", report["test"]["candidate"]),
    ]
    for i, key in enumerate(("baseline", "candidate")):
        sums = [sum(group[key][j] for group in analysis["images"].values()) for j in range(3)]
        if sums != [rows[i][k] for k in ("tp", "fp", "fn")]:
            raise ValueError("Paired image counts disagree with actual report")
    control_path = root / "proposal-verifier-threshold-control.json"
    if control_path.is_file():
        control = load(control_path.name)
        if control["selection_sha256"] != report["frozen"]["selection_sha256"]:
            raise ValueError("Threshold control used different captures")
        rows.append(row("Raw threshold control", control["test"]["selected"]))
    ceiling = analysis["proposal_pool_oracle"]
    if ceiling["gt"] != rows[0]["gt"] or any(r["gt"] != rows[0]["gt"] for r in rows):
        raise ValueError("Proposal ceiling/control ground truth differs from actual report")
    return {
        "schema": "visual-proposal-research-card-v1",
        "sources_sha256": sources,
        "scope": report["scope"],
        "images": report["images"],
        "proposal_floor": report["proposal_floor"],
        "validation_gate_passed": report["frozen"]["validation_gate_passed"],
        "test_gate_passed": report["test"]["gate_passed"],
        "rows": rows,
        "paired_intervals": analysis["paired_intervals"],
        "ceiling": {
            k: ceiling[k]
            for k in (
                "gt",
                "geometric_matches",
                "class_aware_matches",
                "geometric_recall_ceiling",
                "class_aware_recall_ceiling",
                "by_size",
            )
        },
        "score_match": {
            key: {k: r[k] for k in ("n", "ece", "brier")}
            for key, r in analysis["score_match_diagnostics"].items()
        },
        "performance": {
            "seconds": report["split_inference_seconds"],
            "peak_rss_bytes": report["peak_rss_bytes"],
            "threads": report["threads"],
            "device": report["device"],
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("docs/benchmarks"))
    p.add_argument("--output", type=Path, default=Path("visual_web/reports/proposal-verifier.json"))
    args = p.parse_args()
    args.output.write_text(
        json.dumps(summarize_proposals(args.source), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
