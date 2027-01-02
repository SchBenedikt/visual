"""Replay actual-engine archive metrics from frozen predictions, without weights."""

import argparse
import json
from pathlib import Path

from scripts import evaluate_integrated_multiview as study
from scripts.analyze_integrated_visibility import summarize as visibility_summary
from scripts.replay_adaptive_proposals import equivalent
from scripts.train_region_probe import digest, write_json

FILES = (
    "selection.json",
    "annotations.json",
    "annotations.LICENSE.md",
    "frozen-protocol.json",
    "detector-model-manifest.json",
    "semantic-model-manifest.json",
    "report.json",
    "validation-rows.json",
    "validation-report.json",
    "test-rows.json",
    "test-report.json",
    "visibility-attribution.json",
    "photo-attribution.json",
    "illustrations-reference.json",
)


def load(p):
    return json.loads(p.read_text())


def manifest(root):
    return {
        "schema": "visual-integrated-multiview-archive-v1",
        "files": {name: digest(root / name) for name in FILES},
    }


def replay(root):
    if load(root / "manifest.json") != manifest(root):
        raise ValueError("Archive file hashes differ")
    frozen = load(root / "frozen-protocol.json")
    manifests = frozen["model_manifests"]
    if (
        manifests["detector"] != digest(root / "detector-model-manifest.json")
        or manifests["semantic"] != digest(root / "semantic-model-manifest.json")
        or any(
            manifests[key] is not None
            for key in ("generative", "open_vocabulary", "open_vocabulary_owl", "segmentation")
        )
        or frozen != study.protocol(root, manifests, frozen["threads"])
    ):
        raise ValueError("Protocol or model manifest hashes differ")
    selection = load(root / "selection.json")
    report = load(root / "report.json")
    known_prior = load(study.OLD / "selection.json")
    prior_ids = {r["image_id"] for rows in known_prior["splits"].values() for r in rows}
    groups = [row for rows in selection["splits"].values() for row in rows]
    ids = {row["image_id"] for row in groups}
    hashes = [int(row["dhash"], 16) for row in groups]
    if (
        len(ids) != len(groups)
        or len({r["sha256"] for r in groups}) != len(groups)
        or ids & (set(selection["excluded_image_ids"]) | prior_ids)
        or min((a ^ b).bit_count() for i, a in enumerate(hashes) for b in hashes[:i]) <= 4
        or {s: len(rows) for s, rows in selection["splits"].items()} != study.SIZES
        or {r["id"] for r in load(root / "annotations.json")["images"]} != ids
        or report["protocol_sha256"] != digest(root / "frozen-protocol.json")
    ):
        raise ValueError("Capture selection or report provenance differs")
    for split, groups in selection["splits"].items():
        rows = load(root / f"{split}-rows.json")
        if [(r["image_id"], r["source_sha256"]) for r in rows] != [
            (g["image_id"], g["sha256"]) for g in groups
        ]:
            raise ValueError("Exact capture alignment differs")
        for row in rows:
            for k in ("baseline", "candidate"):
                actual = row[k]
                predictions = actual["predictions"]
                for region in actual["regions"]:
                    if (
                        not (0 <= region["index"] < len(predictions))
                        or len(region["vector_sha256"]) != 64
                    ):
                        raise ValueError("Invalid region embedding index or digest")
                progress = actual["progress"]
                if (
                    progress[-1][0] != "finalizing"
                    or actual["analysis"]["extended_vocabulary"]["status"] != "missing_model"
                ):
                    raise ValueError("Unexpected engine stage coverage")
            for p in row["candidate"]["predictions"]:
                if "admission_rank" in p and (
                    p["admission_head_sha256"] != frozen["frozen_head_sha256"]
                    or p["score_type"] != "detector_score"
                    or p["admission_rank"] < frozen["rank_cutoff"]
                ):
                    raise ValueError("Invalid admission provenance")
        if (
            visibility_summary(rows, root / "annotations.json")
            != load(root / "visibility-attribution.json")[split]
        ):
            raise ValueError(f"Post-hoc descriptive {split} visibility attribution differs")
        recomputed = study.summarize(rows, root / "annotations.json")
        if not equivalent(recomputed, report[split]) or not equivalent(
            recomputed, load(root / f"{split}-report.json")
        ):
            raise ValueError(f"Replayed {split} metrics differ")
        print(
            split, recomputed["emitted"]["gate"], recomputed["default_visible"]["gate"], flush=True
        )
    if report["enabled_in_production"] or report["both_gates_passed"] != all(
        report[s]["passed"] for s in study.SIZES
    ):
        raise ValueError("Incorrect production or gate conclusion")
    return report["both_gates_passed"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--prepare-manifest", action="store_true")
    args = p.parse_args()
    if args.prepare_manifest:
        write_json(args.archive / "manifest.json", manifest(args.archive))
    print("Independent integrated replay gates passed:", replay(args.archive))


if __name__ == "__main__":
    main()
