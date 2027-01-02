"""Recompute the archived RF-DETR replacement study from real prediction rows."""

import argparse
import json
from pathlib import Path

from scripts import evaluate_rf_detr as rf
from scripts.replay_adaptive_proposals import equivalent
from scripts.train_region_probe import digest, write_json

FILES = (
    "frozen-protocol.json",
    "model-manifest.json",
    "frozen-choice.json",
    "validation-candidates.json",
    "report.json",
    "validation-rows.json",
    "validation-timings.json",
    "test-rows.json",
    "test-timings.json",
)


def load(p):
    return json.loads(p.read_text())


def manifest(root, base):
    return {
        "schema": "visual-rfdetr-archive-v1",
        "files": {f: digest(root / f) for f in FILES},
        "baseline_files": {
            f: digest(base / f)
            for f in (
                "selection.json",
                "annotations.json",
                "validation-rows.json",
                "test-rows.json",
            )
        },
    }


def replay(root, base):
    if load(root / "manifest.json") != manifest(root, base):
        raise ValueError("Archive hash mismatch")
    selection = load(base / "selection.json")
    protocol = load(root / "frozen-protocol.json")
    report = load(root / "report.json")
    frozen_choice = load(root / "frozen-choice.json")
    if (
        protocol != rf.protocol(base)
        or report["protocol_sha256"] != digest(root / "frozen-protocol.json")
        or report["choice_sha256"] != digest(root / "frozen-choice.json")
        or report["model_manifest_sha256"] != digest(root / "model-manifest.json")
        or load(root / "model-manifest.json")["sha256"]["model.safetensors"] != rf.WEIGHT_SHA
    ):
        raise ValueError("Frozen comparison provenance mismatch")
    choice = frozen_choice["choice"]
    for split in ("validation", "test"):
        expected = [r["image_id"] for r in selection["splits"][split]]
        rows = load(root / f"{split}-rows.json")
        times = load(root / f"{split}-timings.json")
        baseline = load(base / f"{split}-rows.json")
        if set(rows) != {"rf_global", "rf_uniform_raw", "rf_uniform"} or any(
            [r["image_id"] for r in serie] != expected
            for serie in (*rows.values(), times, *baseline.values())
        ):
            raise ValueError("Prediction alignment differs")
        for raw, fused, timing in zip(
            rows["rf_uniform_raw"], rows["rf_uniform"], times, strict=True
        ):
            # Native rows share one model score type; original boxes remain exact.
            result = (
                rf.fuse(raw["predictions"]) if timing["uniform_passes"] > 1 else raw["predictions"]
            )
            if [rf.study.small_row(r) for r in result] != fused["predictions"]:
                raise ValueError("Native RF fusion cannot be replayed")
        if split == "validation":
            actual_choice, candidates = rf.choose(
                rows, baseline["baseline"], base / "annotations.json"
            )
            if actual_choice != choice or not equivalent(
                candidates, load(root / "validation-candidates.json")
            ):
                raise ValueError("Validation choice differs")
        actual = rf.summarize(
            rows,
            baseline["baseline"],
            baseline["baseline_raw"],
            base / "annotations.json",
            choice,
            times,
        )
        if not equivalent(actual, report[split]):
            raise ValueError(f"{split} report differs from replay")
        print(split, actual["gate"], flush=True)
    if report["enabled_in_production"] or report["both_gates_passed"] != all(
        report[s]["gate"]["passed"] for s in ("validation", "test")
    ):
        raise ValueError("Incorrect deployment indication")
    return report["both_gates_passed"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("baseline_archive", type=Path)
    p.add_argument("--prepare-manifest", action="store_true")
    args = p.parse_args()
    if args.prepare_manifest:
        write_json(args.archive / "manifest.json", manifest(args.archive, args.baseline_archive))
    print("Independent RF-DETR replay gates passed:", replay(args.archive, args.baseline_archive))


if __name__ == "__main__":
    main()
