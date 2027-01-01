"""Recompute published GroundingDINO research from frozen public annotations/rows.

No model download or source pixels required. Timing measurements are archived,
not reproduced by metric-only replay.
"""

import argparse
import json
from pathlib import Path

from scripts import evaluate_adaptive_proposals as prior
from scripts import evaluate_complementary_dino as study
from scripts.replay_adaptive_proposals import equivalent
from scripts.train_region_probe import digest


def load(path):
    return json.loads(path.read_text())


def replay(root):
    manifest = load(root / "manifest.json")
    expected_files = {
        "annotations.json",
        "annotations.LICENSE.md",
        "selection.json",
        "frozen-rule.json",
        "report.json",
        "dino-model-manifest.json",
        "illustrations-reference.json",
    } | {
        f"{split}-{suffix}.json"
        for split in study.SIZES
        for suffix in ("rows", "timings", "baseline-timings", "dino-timings")
    }
    if (
        manifest["schema"] != "visual-complementary-dino-v1"
        or set(manifest["files"]) != expected_files
    ):
        raise ValueError("Incomplete manifest")
    for name, sha in manifest["files"].items():
        if Path(name).name != name or digest(root / name) != sha:
            raise ValueError(f"Research archive differs: {name}")
    report = load(root / "report.json")
    rule = load(root / "frozen-rule.json")
    if (
        report["rule"] != rule
        or rule["selection_sha256"] != digest(root / "selection.json")
        or rule["annotation_sha256"] != digest(root / "annotations.json")
        or rule["software_sha256"] != digest(study.__file__)
        or report["resources"]["dino"]["manifest_sha256"]
        != digest(root / "dino-model-manifest.json")
        or load(root / "dino-model-manifest.json")["files"]["model.safetensors"]["sha256"]
        != study.WEIGHT_SHA
    ):
        raise ValueError("Report does not match frozen research")
    selection = load(root / "selection.json")
    old = set(selection["excluded_image_ids"])
    groups = [row for rows in selection["splits"].values() for row in rows]
    ids = {row["image_id"] for row in groups}
    hashes = [int(r["dhash"], 16) for r in groups]
    if (
        ids & old
        or len(ids) != len(groups)
        or len({r["sha256"] for r in groups}) != len(groups)
        or min((a ^ b).bit_count() for i, a in enumerate(hashes) for b in hashes[:i]) <= 4
        or {r["id"] for r in load(root / "annotations.json")["images"]} != ids
        or selection["annotation_sha256"] != study.prior.ANNOTATION_SHA
        or selection["shard_sha256"] != study.prior.SHARD_HASHES["val"]
        or {split: len(rows) for split, rows in selection["splits"].items()} != study.SIZES
    ):
        raise ValueError("Overlapping frozen data")
    for split, expected in selection["splits"].items():
        archived = load(root / f"{split}-rows.json")
        base = {key: archived[key] for key in ("global", "baseline_raw", "baseline")}
        dino = {key: archived[key] for key in ("dino_global", "dino_flip")}
        rows = study.merge_records(base, dino)
        if rows != archived:
            raise ValueError("Archived fusion was not reproducible")
        if any(
            [r["image_id"] for r in series] != [r["image_id"] for r in expected]
            for series in rows.values()
        ):
            raise ValueError("Image alignment differs")
        timings = load(root / f"{split}-timings.json")
        base_time, dino_time = [
            load(root / f"{split}-{stage}-timings.json") for stage in ("baseline", "dino")
        ]
        if any(
            [r["image_id"] for r in records] != [r["image_id"] for r in expected]
            for records in (timings, base_time, dino_time)
        ):
            raise ValueError("Timing image alignment differs")
        for t, a, b, x, y, c, d in zip(
            timings,
            base_time,
            dino_time,
            rows["dino_global"],
            rows["dino_flip"],
            rows["candidate"],
            rows["baseline"],
            strict=True,
        ):
            calculated = {
                "image_id": a["image_id"],
                "baseline_seconds": a["seconds"],
                "candidate_seconds": a["seconds"] + b["seconds"],
                "baseline_passes": a["detail"],
                "candidate_passes": a["detail"] + 2,
                "raw_detail_count": len(x["predictions"]) + len(y["predictions"]),
                "corroborated_count": len(
                    study.stable_candidates(x["predictions"], y["predictions"])
                ),
                "added_count": len(c["predictions"]) - len(d["predictions"]),
            }
            if not equivalent(t, calculated):
                raise ValueError("Merged timing/proposal count differs")
        if report[split]["unmapped_dino_phrases"] != sum(t["detail"] for t in dino_time):
            raise ValueError("Unmapped label count differs")
        actual = prior.summarize(root / "annotations.json", rows, timings)
        for field in (
            "metrics",
            "ceilings",
            "gate",
            "image_counts",
            "category_counts",
            "score_match_diagnostics",
            "detail_counts",
            "paired_intervals",
            "runtime",
        ):
            if not equivalent(actual[field], report[split][field]):
                raise ValueError(f"{split}: replay mismatch {field}")
        if not equivalent(
            prior.measure(root / "annotations.json", rows["direct"]),
            report[split]["direct_union_diagnostic"],
        ):
            raise ValueError("Direct union control differs")
        if not equivalent(
            prior.measure(root / "annotations.json", rows["dino_global"]),
            report[split]["dino_only"],
        ):
            raise ValueError("DINO-only replay differs")
        if not equivalent(
            study.proposal_ceiling(root / "annotations.json", rows["dino_global"]),
            report[split]["dino_native_ceiling"],
        ):
            raise ValueError("DINO geometry ceiling differs")
        print(split, actual["gate"], flush=True)
    if report["enabled_in_production"] or report["both_gates_passed"] != all(
        report[s]["gate"]["passed"] for s in selection["splits"]
    ):
        raise ValueError("Quality-gate report differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    replay(parser.parse_args().archive)


if __name__ == "__main__":
    main()
