"""Replay archived adaptive-proposal metrics without models or image pixels."""

import argparse
import json
import math
from pathlib import Path

from scripts.evaluate_adaptive_proposals import SIZES, summarize
from scripts.evaluate_region_probe_detector import ANNOTATION_SHA
from scripts.train_region_probe import SHARD_HASHES, digest, write_json

FILES = (
    "selection.json",
    "frozen-rule.json",
    "annotations.json",
    "validation-rows.json",
    "validation-timings.json",
    "test-rows.json",
    "test-timings.json",
    "report.json",
)


def manifest(archive):
    return {
        "schema": "visual-adaptive-detail-archive-v1",
        "source_annotations_sha256": ANNOTATION_SHA,
        "public_shard_sha256": SHARD_HASHES["val"],
        "sha256": {name: digest(archive / name) for name in FILES},
    }


def equivalent(actual, expected):
    """Allow only numerical roundoff across NumPy/CPU, never changed counts or IDs."""
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, float):
        return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            equivalent(actual[k], expected[k]) for k in actual
        )
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            equivalent(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def replay(archive):
    archive = Path(archive)
    if json.loads((archive / "manifest.json").read_text()) != manifest(archive):
        raise ValueError("Archived input hash mismatch")

    def load(name):
        return json.loads((archive / name).read_text())

    report, selection, rule = (
        load("report.json"),
        load("selection.json"),
        load("frozen-rule.json"),
    )
    if (
        rule["selection_sha256"] != digest(archive / "selection.json")
        or report["rule_sha256"] != digest(archive / "frozen-rule.json")
        or report["rule"] != rule
        or report["enabled_in_production"] is not False
        or rule["software_sha256"]
        != digest(Path(__file__).with_name("evaluate_adaptive_proposals.py"))
        or selection["annotation_sha256"] != ANNOTATION_SHA
        or selection["shard_sha256"] != SHARD_HASHES["val"]
    ):
        raise ValueError("Report provenance mismatch")
    all_groups = [row for group in selection["splits"].values() for row in group]
    all_ids = {row["image_id"] for row in all_groups}
    fingerprints = [int(row["dhash"], 16) for row in all_groups]
    if (
        len(all_ids) != len(all_groups)
        or len({row["sha256"] for row in all_groups}) != len(all_groups)
        or all_ids & set(selection["excluded_image_ids"])
        or min((a ^ b).bit_count() for j, a in enumerate(fingerprints) for b in fingerprints[:j])
        <= 4
    ):
        raise ValueError("Frozen split overlap")
    annotations = load("annotations.json")
    if set(row["id"] for row in annotations["images"]) != all_ids:
        raise ValueError("Annotation subset does not match frozen selection")
    checks = {}
    for split, expected_n in SIZES.items():
        ids = [row["image_id"] for row in selection["splits"][split]]
        rows, timings = load(f"{split}-rows.json"), load(f"{split}-timings.json")
        if (
            len(ids) != expected_n
            or any([row["image_id"] for row in group] != ids for group in rows.values())
            or [row["image_id"] for row in timings] != ids
        ):
            raise ValueError("Recorded prediction IDs differ from frozen split")
        result = summarize(archive / "annotations.json", rows, timings)
        if not equivalent(result, report[split]):
            raise ValueError(f"Recorded {split} metrics or paired diagnostics differ")
        checks[split] = {
            "images": len(ids),
            "gate": result["gate"],
            "baseline": result["metrics"]["baseline"]["fixed_score"]["by_area"]["all"],
            "candidate": result["metrics"]["candidate"]["fixed_score"]["by_area"]["all"],
        }
    if report["both_gates_passed"] != all(x["gate"]["passed"] for x in checks.values()):
        raise ValueError("Reported gate outcome differs from replay")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("docs/benchmarks/adaptive-proposals"))
    parser.add_argument("--prepare-manifest", action="store_true")
    args = parser.parse_args()
    if args.prepare_manifest:
        write_json(args.archive / "manifest.json", manifest(args.archive))
    print(json.dumps(replay(args.archive), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
