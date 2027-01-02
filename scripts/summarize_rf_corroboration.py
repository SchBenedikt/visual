"""Summarize actual native RF corroboration results for the benchmark dashboard."""

import argparse
import json
from pathlib import Path

from scripts.train_region_probe import digest, write_json


def summarize(root):
    report = json.loads((root / "report.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    choice = json.loads((root / "frozen-choice.json").read_text())
    hashes = {
        k: digest(root / k)
        for k in ("selection.json", "report.json", "frozen-protocol.json", "frozen-choice.json")
    }
    if (
        report["enabled_in_production"]
        or report["protocol_sha256"] != hashes["frozen-protocol.json"]
        or report["choice_sha256"] != hashes["frozen-choice.json"]
    ):
        raise ValueError("Report does not belong to frozen research")
    test = report["test"]
    rows = []
    for key in ("baseline", "candidate", "direct", "learned", "raw_control"):
        r = test["metrics"][key]
        a = r["fixed_score"]["by_area"]["all"]
        rows.append(
            {
                "key": key,
                "rule": choice["choice"].get(key),
                **{k: a[k] for k in ("precision", "recall", "f1", "tp", "fp", "fn", "gt")},
                "small_recall": r["fixed_score"]["by_area"]["small"]["recall"],
                "ap": r["metrics"]["AP"],
                "ap50": r["metrics"]["AP50"],
            }
        )
    return {
        "schema": "visual-rf-corroboration-ui-v1",
        "scope": report["scope"],
        "images": {k: len(v) for k, v in selection["splits"].items()},
        "training_targets": report["training_targets"],
        "validation_gate_passed": report["validation"]["gate"]["passed"],
        "test_gate_passed": test["gate"]["passed"],
        "test_checks": test["gate"]["checks"],
        "rows": rows,
        "paired_intervals": test["paired_intervals"],
        "runtime": test["runtime"],
        "peak_rss_bytes": report["peak_rss_bytes"],
        "source_hashes": hashes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, default=Path("visual_web/reports/rf-corroboration.json"))
    args = p.parse_args()
    write_json(args.output, summarize(args.archive))


if __name__ == "__main__":
    main()
