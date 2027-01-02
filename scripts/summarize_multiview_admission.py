"""Package the actual multiview trial for the web research dashboard."""

import argparse
import json
from pathlib import Path

from scripts.train_region_probe import digest, write_json


def summarize(root):
    report = json.loads((root / "report.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    choice = json.loads((root / "frozen-choice.json").read_text())
    sources = {
        name: digest(root / name)
        for name in ("report.json", "selection.json", "frozen-choice.json", "frozen-protocol.json")
    }
    if (
        report["choice_sha256"] != sources["frozen-choice.json"]
        or report["protocol_sha256"] != sources["frozen-protocol.json"]
    ):
        raise ValueError("Report does not belong to frozen trial")
    test = report["test"]
    if (
        len(test["image_counts"]) != len(selection["splits"]["test"])
        or report["enabled_in_production"]
    ):
        raise ValueError("Wrong test scope or deployment indication")
    rows = []
    for key, label in (
        ("baseline", "Existing uniform RT-DETR"),
        ("candidate", "Learned multiview"),
        ("control", "Raw threshold control"),
    ):
        metric = test["metrics"][key]
        scores = metric["fixed_score"]["by_area"]["all"]
        rows.append(
            {
                "label": label,
                "threshold": metric["fixed_score"]["score_threshold"],
                **{
                    k: scores[k]
                    for k in ("precision", "recall", "f1", "fdr", "tp", "fp", "fn", "gt")
                },
                "small_recall": metric["fixed_score"]["by_area"]["small"]["recall"],
                "ap50": metric["metrics"]["AP50"],
                "ap": metric["metrics"]["AP"],
            }
        )
    for row, key in zip(rows[:2], ("baseline", "candidate"), strict=True):
        if [sum(x[key][i] for x in test["image_counts"].values()) for i in range(3)] != [
            row[k] for k in ("tp", "fp", "fn")
        ]:
            raise ValueError("Paired counts do not match reported metrics")
    result = {
        "schema": "visual-multiview-research-v1",
        "scope": report["scope"],
        "source_hashes": sources,
        "images": {k: len(v) for k, v in selection["splits"].items()},
        "validation_gate_passed": report["validation"]["gate"]["passed"],
        "test_gate_passed": test["gate"]["passed"],
        "rows": rows,
        "learned_weight": choice["selection"]["candidate"]["weight"],
        "ceilings": {
            k: {
                "geometric_recall_ceiling": v["geometric_recall_ceiling"],
                "class_aware_recall_ceiling": v["class_aware_recall_ceiling"],
                "small_geometric_ceiling": v["by_size"]["small"]["geometric_recall_ceiling"],
            }
            for k, v in test["ceilings"].items()
        },
        "runtime": test["runtime"],
        "peak_rss_bytes": report["peak_rss_bytes"],
        "threads": report["threads"],
        "paired_intervals": test["paired_intervals"],
    }

    rf = root / "rf-detr"
    if (rf / "report.json").is_file():
        native = json.loads((rf / "report.json").read_text())
        native_choice = json.loads((rf / "frozen-choice.json").read_text())
        if (
            native["baseline_selection_sha256"] != sources["selection.json"]
            or native["choice_sha256"] != digest(rf / "frozen-choice.json")
            or native["enabled_in_production"]
        ):
            raise ValueError("RF-DETR report does not match the same frozen comparison")
        result["rf_detr"] = {
            "scope": native["scope"],
            "choice": native_choice["choice"],
            "validation_gate_passed": native["validation"]["gate"]["passed"],
            "test_gate_passed": native["test"]["gate"]["passed"],
            "rows": [],
            "ceilings": {},
            "runtime": native["test"]["runtime"],
            "peak_rss_bytes": native["peak_rss_bytes"],
            "report_sha256": digest(rf / "report.json"),
        }
        for key, label in (
            ("baseline", "Existing uniform RT-DETR"),
            ("rf_global", "RF-DETR global (.50)"),
            ("rf_uniform", "RF-DETR tiled (.50)"),
            ("candidate", "Frozen RF-DETR choice"),
        ):
            m = native["test"]["metrics"][key]
            rates = m["fixed_score"]["by_area"]["all"]
            result["rf_detr"]["rows"].append(
                {
                    "label": label,
                    "threshold": m["fixed_score"]["score_threshold"],
                    **{k: rates[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn")},
                    "small_recall": m["fixed_score"]["by_area"]["small"]["recall"],
                    "ap": m["metrics"]["AP"],
                }
            )
        for key, m in native["test"]["ceilings"].items():
            result["rf_detr"]["ceilings"][key] = {
                "geometric": m["geometric_recall_ceiling"],
                "class_aware": m["class_aware_recall_ceiling"],
                "small_geometric": m["by_size"]["small"]["geometric_recall_ceiling"],
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument(
        "--output", type=Path, default=Path("visual_web/reports/multiview-admission.json")
    )
    args = p.parse_args()
    write_json(args.output, summarize(args.archive))


if __name__ == "__main__":
    main()
