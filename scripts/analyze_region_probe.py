"""Paired image-level bootstrap for the frozen COCO or LVIS oracle pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.train_region_probe import SHARD_HASHES, combine, digest, pixel_box, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    args = parser.parse_args()
    import pyarrow.parquet as pq

    if digest(args.val) != SHARD_HASHES["val"]:
        raise ValueError("Unexpected validation shard")
    p = args.pilot
    selection = json.loads((p / "selection.json").read_text())
    frozen = json.loads((p / "frozen-head.json").read_text())
    lvis = selection["schema"] == "visual-lvis-region-probe-v1"
    if not lvis and selection["schema"] != "visual-region-probe-v1":
        raise ValueError("Unsupported oracle selection schema")
    seed = 20270102 if lvis else 20270101
    index = {k: i for i, k in enumerate(sorted(selection["categories"], key=int))} if lvis else {}
    if (
        digest(p / "selection.json") != frozen["selection_sha256" if lvis else "manifest_sha256"]
        or digest(p / "head.npz") != frozen["head_sha256"]
    ):
        raise ValueError("Frozen experiment mismatch")
    with (
        np.load(p / "test.npz", allow_pickle=False) as data,
        np.load(p / "head.npz", allow_pickle=False) as head,
    ):
        x, y = data["features"], data["labels"]
        text, classes, coefficients = [
            head[k] for k in ("text_features", "classes", "coefficients")
        ]
        b = combine(x, text, classes, coefficients, 0).argmax(1) == y
        c = combine(x, text, classes, coefficients, float(head["weight"])).argmax(1) == y
    columns = ["image_id", "width", "height"] + ([] if lvis else ["objects"])
    table = pq.read_table(args.val, columns=columns)
    groups, pos = [], 0
    for group in selection["splits"]["test"]:
        row = table.slice(group["row"], 1).to_pylist()[0]
        if row["image_id"] != group["image_id"]:
            raise ValueError("Image group mismatch")
        labels = []
        if lvis:
            pairs = []
            for annotation in selection["annotations"].get(str(group["image_id"]), []):
                x1, y1, w, h = annotation["bbox"]
                pairs.append((index[str(annotation["category_id"])], [x1, y1, x1 + w, y1 + h]))
        else:
            pairs = zip(row["objects"]["category"], row["objects"]["bbox"], strict=True)
        for cat, box in pairs:
            bounds = pixel_box(box, row["width"], row["height"])
            if bounds[2] - bounds[0] >= 2 and bounds[3] - bounds[1] >= 2:
                labels.append(cat)
        if not np.array_equal(y[pos : pos + len(labels)], labels):
            raise ValueError("Region labels or order mismatch")
        groups.append(
            (
                len(labels),
                int(b[pos : pos + len(labels)].sum()),
                int(c[pos : pos + len(labels)].sum()),
            )
        )
        pos += len(labels)
    if pos != len(y):
        raise ValueError("Region count mismatch")
    samples = np.random.default_rng(seed).integers(0, len(groups), size=(10000, len(groups)))
    counts = np.array(groups)[samples].sum(1)
    delta = (counts[:, 2] - counts[:, 1]) / counts[:, 0]
    mc = y != 0
    report = {
        "bootstrap_seed": seed,
        "bootstrap_replicates": 10000,
        "group_count": len(groups),
        "paired_delta_95_percentile_ci": np.quantile(delta, [0.025, 0.975]).tolist(),
        "wrong_to_right": int((~b & c).sum()),
        "right_to_wrong": int((b & ~c).sum()),
        "selection_sha256": digest(p / "selection.json"),
        "head_sha256": digest(p / "head.npz"),
    }
    if not lvis:
        report["without_person"] = {
            "n": int(mc.sum()),
            "baseline_correct": int(b[mc].sum()),
            "candidate_correct": int(c[mc].sum()),
            "baseline": float(b[mc].mean()),
            "candidate": float(c[mc].mean()),
        }
    write_json(p / "paired-analysis.json", report)


if __name__ == "__main__":
    main()
