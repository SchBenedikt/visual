"""Resume a missing frozen DINO split in bounded per-image checkpoints.

Uses the original frozen inference function and unchanged selection/rule. This
runner changes operational checkpointing only; it cannot change the evaluated
candidate or select a different image subset.
"""

import argparse
import json
import resource
from pathlib import Path

from scripts import evaluate_complementary_dino as study
from scripts.train_region_probe import digest, write_json
from visual_core.model_registry import MODELS, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True, choices=tuple(study.SIZES))
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--threads", default=2, type=int)
    args = p.parse_args()
    root = args.out
    rule = json.loads((root / "frozen-rule.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    if any(
        (
            rule["software_sha256"] != digest(study.__file__),
            rule["selection_sha256"] != digest(root / "selection.json"),
            rule["annotation_sha256"] != digest(root / "annotations.json"),
            study.prior.SHARD_HASHES["val"] != digest(args.val),
            study.prior.ANNOTATION_SHA != digest(args.annotations),
        )
    ):
        raise ValueError("Frozen files changed")
    output = root / f"{args.split}-dino-rows.json"
    timing_path = root / f"{args.split}-dino-timings.json"
    if output.exists() and timing_path.exists():
        raise ValueError("Completed split must not be overwritten")
    key = "open_vocabulary"
    path = verify(args.models, key)
    if digest(path / "model.safetensors") != study.WEIGHT_SHA:
        raise ValueError("Wrong pinned DINO weights")
    import pyarrow.parquet as pq
    import torch
    import transformers

    from visual_core.config import Settings
    from visual_core.engine import Engine

    table = pq.read_table(args.val)
    engine = Engine(
        Settings(models=args.models, tokens={"pilot": "x" * 32}, threads=args.threads, device="cpu")
    )
    _, processor = engine._model(key)
    if len(processor.tokenizer(". ".join(study.COCO_NAMES) + ".")["input_ids"]) > 256:
        raise ValueError("Prompt exceeds capacity")
    checkpoint = root / f"{args.split}-dino-checkpoint.json"
    groups = selection["splits"][args.split]
    identity = {
        "rule_sha256": digest(root / "frozen-rule.json"),
        "split": args.split,
        "model_manifest_sha256": digest(path / "visual-manifest.json"),
        "threads": args.threads,
    }
    state = (
        json.loads(checkpoint.read_text())
        if checkpoint.exists()
        else {"identity": identity, "records": {"dino_global": [], "dino_flip": []}, "timings": []}
    )
    if state["identity"] != identity:
        raise ValueError("Checkpoint differs from frozen rule")
    n = len(state["timings"])
    if n > len(groups) or any(
        [v["image_id"] for v in rows] != [v["image_id"] for v in groups[:n]]
        for rows in (*state["records"].values(), state["timings"])
    ):
        raise ValueError("Checkpoint images differ")
    for i, group in enumerate(groups[n:], n + 1):
        records, timings = study.capture(table, [group], engine, study.dino)
        for field in state["records"]:
            state["records"][field].extend(records[field])
        state["timings"].extend(timings)
        tmp = checkpoint.with_suffix(".tmp")
        write_json(tmp, state)
        tmp.replace(checkpoint)
        print(f"{args.split}: checkpoint {i}/{len(groups)}", flush=True)
    write_json(output, state["records"])
    write_json(timing_path, state["timings"])
    write_json(
        root / "dino-resources.json",
        {
            "model": MODELS[key],
            "manifest_sha256": digest(path / "visual-manifest.json"),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "threads": args.threads,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": "cpu",
            "note": "resumed split; peak RSS of this process only",
        },
    )


if __name__ == "__main__":
    main()
