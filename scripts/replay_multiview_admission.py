"""Re-fit and replay the multiview trial from real archived proposal rows.

No model weights or image bytes needed. Runtime is archived, not re-measured.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import train_multiview_admission as study
from scripts.replay_adaptive_proposals import equivalent
from scripts.train_region_probe import digest, write_json

FILES = (
    "selection.json",
    "annotations.json",
    "annotations.LICENSE.md",
    "frozen-protocol.json",
    "head.json",
    "frozen-choice.json",
    "validation-candidates.json",
    "validation-report.json",
    "report.json",
    "test-predictions.json",
    "illustrations-reference.json",
    "photo-attribution.json",
    "detector-model-manifest.json",
) + tuple(f"{split}-{suffix}.json" for split in study.SIZES for suffix in ("rows", "timings"))


def load(path):
    return json.loads(path.read_text())


def manifest(root):
    return {
        "schema": "visual-multiview-admission-archive-v1",
        "files": {name: digest(root / name) for name in FILES},
    }


def replay(root):
    if load(root / "manifest.json") != manifest(root):
        raise ValueError("Research archive hash mismatch")
    selection, protocol, choice, report = (
        load(root / name)
        for name in ("selection.json", "frozen-protocol.json", "frozen-choice.json", "report.json")
    )
    if (
        protocol["selection_sha256"] != digest(root / "selection.json")
        or protocol["software_sha256"] != digest(study.__file__)
        or choice["head_sha256"] != digest(root / "head.json")
        or choice["protocol_sha256"] != digest(root / "frozen-protocol.json")
        or report["protocol_sha256"] != digest(root / "frozen-protocol.json")
        or report["choice_sha256"] != digest(root / "frozen-choice.json")
        or report["model_manifest_sha256"] != digest(root / "detector-model-manifest.json")
        or selection["shard_sha256"] != study.prior.SHARD_HASHES["val"]
        or selection["annotation_sha256"] != study.prior.ANNOTATION_SHA
    ):
        raise ValueError("Frozen protocol or report provenance mismatch")
    groups = [row for rows in selection["splits"].values() for row in rows]
    ids = {row["image_id"] for row in groups}
    hashes = [int(row["dhash"], 16) for row in groups]
    if (
        len(ids) != len(groups)
        or len({r["sha256"] for r in groups}) != len(groups)
        or ids & set(selection["excluded_image_ids"])
        or min((a ^ b).bit_count() for i, a in enumerate(hashes) for b in hashes[:i]) <= 4
        or {s: len(rows) for s, rows in selection["splits"].items()} != study.SIZES
        or {r["id"] for r in load(root / "annotations.json")["images"]} != ids
    ):
        raise ValueError("Frozen capture overlap or annotation mismatch")
    all_rows = {}
    for split, groups in selection["splits"].items():
        expected_ids = [r["image_id"] for r in groups]
        rows = load(root / f"{split}-rows.json")
        times = load(root / f"{split}-timings.json")
        if set(rows) != {"global", "baseline_raw", "baseline", "candidate_raw", "pool"} or any(
            [r["image_id"] for r in series] != expected_ids for series in (*rows.values(), times)
        ):
            raise ValueError("Misaligned capture rows")
        # Reconstruct class-aware fusion from the exact raw proposals. Ensure
        # provenance is preserved rather than silently discarding hard negatives.
        for b, c, base, pool, t in zip(
            rows["baseline_raw"],
            rows["candidate_raw"],
            rows["baseline"],
            rows["pool"],
            times,
            strict=True,
        ):
            actual_base = study.fuse(b["predictions"]) if t["uniform_tiles"] else b["predictions"]
            actual_pool = (
                study.fuse(c["predictions"])
                if t["uniform_tiles"] or t["fine_tiles"]
                else c["predictions"]
            )
            if [study.small_row(r) for r in actual_base] != base["predictions"] or [
                study.small_row(r) for r in actual_pool
            ] != pool["predictions"]:
                raise ValueError("Fusion cannot be independently replayed")
        all_rows[split] = rows, times
    ann = root / "annotations.json"
    head, types = study.fit_head(all_rows["train"][0], ann)
    archived_head = {k: np.asarray(v) for k, v in load(root / "head.json").items()}
    if types != report["training_target_types"] or not all(
        np.allclose(head[k], archived_head[k], rtol=1e-10, atol=1e-10) for k in head
    ):
        raise ValueError("Training does not reproduce archived head")
    selected, candidates = study.choose(all_rows["validation"][0], ann, archived_head)
    if selected != choice["selection"] or not equivalent(
        candidates, load(root / "validation-candidates.json")
    ):
        raise ValueError("Frozen validation selection differs")
    for split in ("validation", "test"):
        rows, times = all_rows[split]
        actual, predictions = study.describe(rows, ann, archived_head, selected, times)
        if not equivalent(actual, report[split]):
            raise ValueError(f"{split} report differs from replay")
        if split == "test" and not equivalent(predictions, load(root / "test-predictions.json")):
            raise ValueError("Held-out predictions differ from replay")
        print(split, actual["gate"], flush=True)
    if report["enabled_in_production"] or report["both_gates_passed"] != all(
        report[s]["gate"]["passed"] for s in ("validation", "test")
    ):
        raise ValueError("Incorrect deployment or gate status")
    return report["both_gates_passed"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--prepare-manifest", action="store_true")
    args = p.parse_args()
    if args.prepare_manifest:
        write_json(args.archive / "manifest.json", manifest(args.archive))
    print("Independent replay gates passed:", replay(args.archive))


if __name__ == "__main__":
    main()
