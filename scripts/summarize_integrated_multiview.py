"""Package the actual-engine evaluation for the historical benchmark UI."""

import argparse
import json
from pathlib import Path

from scripts.train_region_probe import digest, write_json


def summarize(root):
    report = json.loads((root / "report.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    source_hashes = {
        k: digest(root / k) for k in ("selection.json", "frozen-protocol.json", "report.json")
    }
    if (
        report["enabled_in_production"]
        or report["protocol_sha256"] != source_hashes["frozen-protocol.json"]
    ):
        raise ValueError("Report does not belong to frozen research")
    test = report["test"]
    return {
        "schema": "visual-integrated-multiview-card-v1",
        "scope": report["scope"],
        "images": {k: len(v) for k, v in selection["splits"].items()},
        "validation_gate_passed": report["validation"]["passed"],
        "test_gate_passed": test["passed"],
        "views": {
            key: {
                "passed": test[key]["gate"]["passed"],
                "checks": test[key]["gate"]["checks"],
                "rows": [
                    {
                        "name": name,
                        **{
                            k: row["fixed_score"]["by_area"]["all"][k]
                            for k in ("precision", "recall", "f1", "tp", "fp", "fn", "gt")
                        },
                        "ap": row["metrics"]["AP"],
                        "ap50": row["metrics"]["AP50"],
                        "small_recall": row["fixed_score"]["by_area"]["small"]["recall"],
                    }
                    for name, row in test[key]["metrics"].items()
                ],
                "paired_intervals": test[key]["paired_intervals"],
            }
            for key in ("emitted", "default_visible")
        },
        "downstream_invariants": test["downstream_invariants"],
        "runtime": test["runtime"],
        "peak_rss_bytes": report["peak_rss_bytes"],
        "source_hashes": source_hashes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument(
        "--output", type=Path, default=Path("visual_web/reports/integrated-multiview.json")
    )
    args = p.parse_args()
    write_json(args.output, summarize(args.archive))


if __name__ == "__main__":
    main()
