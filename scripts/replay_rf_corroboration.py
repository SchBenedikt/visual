"""Independent replay of actual hidden proposal corroboration training and gates."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import evaluate_rf_corroboration as study
from scripts.analyze_rf_promotions import describe as promotion_evidence
from scripts.replay_adaptive_proposals import equivalent
from scripts.train_region_probe import digest, write_json

FILES = (
    "selection.json",
    "annotations.json",
    "annotations.LICENSE.md",
    "frozen-protocol.json",
    "detector-model-manifest.json",
    "semantic-model-manifest.json",
    "rf-model-manifest.json",
    "head.json",
    "frozen-choice.json",
    "train-rows.json",
    "validation-rows.json",
    "test-rows.json",
    "validation-candidates.json",
    "validation-report.json",
    "report.json",
    "promotion-evidence.json",
    "photo-attribution.json",
    "illustrations-reference.json",
)


def load(p):
    return json.loads(p.read_text())


def manifest(root):
    return {
        "schema": "visual-rf-corroboration-archive-v1",
        "files": {name: digest(root / name) for name in FILES},
    }


def replay(root):
    if load(root / "manifest.json") != manifest(root):
        raise ValueError("Archive hash mismatch")
    frozen = load(root / "frozen-protocol.json")
    sel = load(root / "selection.json")
    report = load(root / "report.json")
    choice = load(root / "frozen-choice.json")
    native = frozen["native_model_manifests"]
    if (
        native["detector"] != digest(root / "detector-model-manifest.json")
        or native["semantic"] != digest(root / "semantic-model-manifest.json")
        or frozen["rf_manifest"] != load(root / "rf-model-manifest.json")
        or frozen != study.protocol(root, native, frozen["rf_manifest"], frozen["threads"])
        or report["protocol_sha256"] != digest(root / "frozen-protocol.json")
        or report["choice_sha256"] != digest(root / "frozen-choice.json")
        or choice["head_sha256"] != digest(root / "head.json")
        or choice["protocol_sha256"] != digest(root / "frozen-protocol.json")
    ):
        raise ValueError("Frozen protocol or model manifest mismatch")
    prior = load(study.INTEGRATED)
    prior_ids = {x["image_id"] for rows in prior["splits"].values() for x in rows}
    groups = [row for rows in sel["splits"].values() for row in rows]
    ids = {r["image_id"] for r in groups}
    hashes = [int(r["dhash"], 16) for r in groups]
    if (
        len(ids) != len(groups)
        or len({r["sha256"] for r in groups}) != len(groups)
        or ids & (set(sel["excluded_image_ids"]) | prior_ids)
        or min((a ^ b).bit_count() for i, a in enumerate(hashes) for b in hashes[:i]) <= 4
        or {s: len(rows) for s, rows in sel["splits"].items()} != study.SIZES
        or {r["id"] for r in load(root / "annotations.json")["images"]} != ids
    ):
        raise ValueError("Capture group overlap or annotation mismatch")
    rows = {}
    for split, group in sel["splits"].items():
        rows[split] = load(root / f"{split}-rows.json")
        if [(r["image_id"], r["source_sha256"]) for r in rows[split]] != [
            (g["image_id"], g["sha256"]) for g in group
        ]:
            raise ValueError("Capture alignment mismatch")
        for row in rows[split]:
            if (
                row["baseline"]["analysis"]["extended_vocabulary"]["status"] != "missing_model"
                or len(row["baseline"]["embedding_sha256"]) != 64
                or any(
                    region["index"] >= len(row["baseline"]["predictions"])
                    or len(region["sha256"]) != 64
                    for region in row["baseline"]["regions"]
                )
            ):
                raise ValueError("Actual pipeline output differs")
    ann = root / "annotations.json"
    head, types = study.fit_head(rows["train"], ann)
    if types != report["training_targets"] or not all(
        np.allclose(v, load(root / "head.json")[k], rtol=1e-12, atol=1e-12) for k, v in head.items()
    ):
        raise ValueError("Refitted head mismatch")
    choice_replay, candidates = study.choose(rows["validation"], ann, head)
    if choice_replay != choice["choice"] or not equivalent(
        candidates, load(root / "validation-candidates.json")
    ):
        raise ValueError("Validation choice differs")
    for split in ("validation", "test"):
        if not equivalent(
            {
                key: promotion_evidence(rows[split], ann, choice_replay[key], head)
                for key in ("candidate", "direct")
            },
            load(root / "promotion-evidence.json")[split],
        ):
            raise ValueError(f"Replayed {split} witness attribution differs")
        actual = study.describe(rows[split], ann, head, choice_replay)
        if not equivalent(actual, report[split]):
            raise ValueError(f"Replayed {split} metrics differ")
        print(split, actual["gate"], flush=True)
    if report["enabled_in_production"] or report["both_gates_passed"] != all(
        report[s]["gate"]["passed"] for s in ("validation", "test")
    ):
        raise ValueError("Report incorrectly represents gate/deployment decision")
    return report["both_gates_passed"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--prepare-manifest", action="store_true")
    args = p.parse_args()
    if args.prepare_manifest:
        write_json(args.archive / "manifest.json", manifest(args.archive))
    print("Independent RF corroboration replay gates passed:", replay(args.archive))


if __name__ == "__main__":
    main()
