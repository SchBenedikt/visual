"""Train a long-tail region probe on official LVIS v1 annotations.

All image groups are distinct from the COCO pilot and its known historical
COCO groups. Uses local pinned image shards and model weights. This evaluates
classification with annotated regions, not open-vocabulary detection AP.
"""

import argparse
import hashlib
import io
import json
import random
import resource
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from scripts.train_region_probe import (
    SHARD_HASHES,
    combine,
    digest,
    fingerprint,
    known_ids,
    pixel_box,
    train_head,
    write_json,
)
from visual_core.model_registry import MODELS, verify

SEED = 20270102
LVIS_HASHES = {
    "train": "334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba",
    "val": "5cae9a3c79aadb667550c2b5dcf7f4d86e059a41ec91ef690225b667e28e9ba5",
}


def read_lvis(path, split, field):
    import ijson

    with ZipFile(path) as archive:
        with archive.open(f"lvis_v1_{split}.json") as stream:
            yield from ijson.items(stream, field + ".item", use_float=True)


def freeze(paths, annotations, prior, sizes):
    import pyarrow.parquet as pq

    rng = random.Random(SEED)
    excluded = set(prior["known_excluded_ids"]) | known_ids(
        Path(__file__).resolve().parents[1] / "docs"
    )
    past = [r for s in prior["splits"].values() for r in s]
    excluded.update(r["image_id"] for r in past)
    hashes = {r["sha256"] for r in past}
    fingerprints = [int(r["dhash"], 16) for r in past]
    categories = {}
    selected = {}
    annotations_by_image = {}
    for shard, splits in (("train", ("train",)), ("val", ("validation", "test"))):
        category_rows = sorted(
            read_lvis(annotations[shard], shard, "categories"), key=lambda c: c["id"]
        )
        current = {
            c["id"]: {"name": c["name"], "synonyms": c["synonyms"], "frequency": c["frequency"]}
            for c in category_rows
        }
        if categories and current != categories:
            raise ValueError("LVIS train/val taxonomy differs")
        categories = current
        image_ids = {row["id"] for row in read_lvis(annotations[shard], shard, "images")}
        table = pq.read_table(paths[shard])
        ids = table["image_id"].to_pylist()
        order = [i for i, id_ in enumerate(ids) if id_ in image_ids and id_ not in excluded]
        rng.shuffle(order)
        pointer = 0
        shard_selected = []
        for split in splits:
            rows = []
            while len(rows) < sizes[split] and pointer < len(order):
                index = order[pointer]
                pointer += 1
                row = table.slice(index, 1).to_pylist()[0]
                raw = row["image"]["bytes"]
                sha = hashlib.sha256(raw).hexdigest()
                if sha in hashes or row["image_id"] in excluded:
                    continue
                with Image.open(io.BytesIO(raw)) as im:
                    phash = fingerprint(im)
                    if im.size != (row["width"], row["height"]):
                        raise ValueError("Image dimensions mismatch")
                if any((phash ^ old).bit_count() <= 4 for old in fingerprints):
                    continue
                hashes.add(sha)
                fingerprints.append(phash)
                excluded.add(row["image_id"])
                item = {
                    "image_id": row["image_id"],
                    "row": index,
                    "sha256": sha,
                    "dhash": f"{phash:016x}",
                }
                rows.append(item)
                shard_selected.append(item["image_id"])
            if len(rows) != sizes[split]:
                raise ValueError(f"Insufficient eligible groups in {split}")
            selected[split] = rows
        targets = set(shard_selected)
        for ann in read_lvis(annotations[shard], shard, "annotations"):
            if ann["image_id"] in targets:
                annotations_by_image.setdefault(ann["image_id"], []).append(
                    {
                        "id": ann["id"],
                        "category_id": ann["category_id"],
                        "bbox": ann["bbox"],
                        "area": ann["area"],
                    }
                )
        print(
            "Frozen",
            shard,
            len(shard_selected),
            "groups",
            sum(len(annotations_by_image.get(i, [])) for i in shard_selected),
            "regions",
            flush=True,
        )
    return {
        "schema": "visual-lvis-region-probe-v1",
        "seed": SEED,
        "coco_shards": SHARD_HASHES,
        "lvis_annotations": LVIS_HASHES,
        "categories": categories,
        "splits": selected,
        "annotations": annotations_by_image,
        "prior_excluded_image_ids": sorted(
            {r["image_id"] for r in past} | set(prior["known_excluded_ids"])
        ),
    }


def embed(path, groups, annotations, indices, engine, batch):
    import pyarrow.parquet as pq

    start = time.perf_counter()
    table = pq.read_table(path)
    crops, labels, sizes, features = [], [], [], []

    def flush():
        if crops:
            features.append(engine._images(crops).cpu().numpy())
            for im in crops:
                im.close()
            crops.clear()

    for i, group in enumerate(groups, 1):
        row = table.slice(group["row"], 1).to_pylist()[0]
        if (
            row["image_id"] != group["image_id"]
            or hashlib.sha256(row["image"]["bytes"]).hexdigest() != group["sha256"]
        ):
            raise ValueError("Frozen LVIS image mismatch")
        with Image.open(io.BytesIO(row["image"]["bytes"])) as original:
            with original.convert("RGB") as image:
                for ann in annotations.get(str(group["image_id"]), []):
                    x, y, w, h = ann["bbox"]
                    box = pixel_box([x, y, x + w, y + h], *image.size)
                    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                        continue
                    crops.append(image.crop(box))
                    labels.append(indices[str(ann["category_id"])])
                    sizes.append(ann["area"])
                    if len(crops) >= batch:
                        flush()
        if i % 20 == 0:
            print(
                i,
                len(groups),
                "images;",
                len(labels),
                "regions;",
                round(time.perf_counter() - start, 1),
                "s",
                flush=True,
            )
    flush()
    return np.concatenate(features), np.array(labels), np.array(sizes), time.perf_counter() - start


def metrics(scores, labels, areas, categories, trained):
    guess = scores.argmax(1)
    right = guess == labels
    count = np.bincount(labels, minlength=len(categories))
    correct = np.bincount(labels[right], minlength=len(categories))

    def row(mask):
        return {
            "support": int(mask.sum()),
            "correct": int(right[mask].sum()),
            "top1": float(right[mask].mean()) if mask.any() else None,
        }

    freq = np.array([c["frequency"] for c in categories])
    seen = np.isin(labels, trained)
    return {
        "support": len(labels),
        "correct": int(right.sum()),
        "top1": float(right.mean()),
        "macro_top1": float(np.mean(correct[count > 0] / count[count > 0])),
        "categories_present": int((count > 0).sum()),
        "trained": row(seen),
        "untrained": row(~seen),
        "rare": row(freq[labels] == "r"),
        "common": row(freq[labels] == "c"),
        "frequent": row(freq[labels] == "f"),
        "small": row(areas < 1024),
        "categories": {
            categories[i]["name"]: {"support": int(count[i]), "correct": int(correct[i])}
            for i in np.flatnonzero(count)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "val", "lvis-train", "lvis-val", "prior", "models", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train-images", type=int, default=200)
    parser.add_argument("--validation-images", type=int, default=50)
    parser.add_argument("--test-images", type=int, default=80)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    paths = {"train": args.train, "val": args.val}
    archives = {"train": args.lvis_train, "val": args.lvis_val}
    for key in paths:
        if digest(paths[key]) != SHARD_HASHES[key] or digest(archives[key]) != LVIS_HASHES[key]:
            raise ValueError("Unexpected dataset revision")
    prior = json.loads(args.prior.read_text())
    sizes = {k: getattr(args, k + "_images") for k in ("train", "validation", "test")}
    selection = args.out / "selection.json"
    if not selection.exists():
        manifest = freeze(paths, archives, prior, sizes)
        manifest["prior_manifest_sha256"] = digest(args.prior)
        write_json(selection, manifest)
    manifest = json.loads(selection.read_text())
    if (
        manifest["prior_manifest_sha256"] != digest(args.prior)
        or {k: len(v) for k, v in manifest["splits"].items()} != sizes
    ):
        raise ValueError("Frozen manifest mismatch")
    print("Selected", digest(selection), flush=True)
    if args.prepare_only:
        return
    model = verify(args.models, "semantic")
    from visual_core.config import Settings
    from visual_core.engine import Engine

    engine = Engine(
        Settings(models=args.models, device="cpu", threads=args.threads, tokens={"pilot": "x" * 32})
    )
    ids = sorted(manifest["categories"], key=int)
    categories = [manifest["categories"][i] for i in ids]
    indices = {key: i for i, key in enumerate(ids)}
    concepts = ["a photo of " + c["name"].replace("_", " ") for c in categories]
    text = np.concatenate(
        [
            engine._text_features(concepts[i : i + 32]).cpu().numpy()
            for i in range(0, len(concepts), 32)
        ]
    )
    split_features = {}
    for split in ("train", "validation", "test"):
        x, y, a, seconds = embed(
            paths["train" if split == "train" else "val"],
            manifest["splits"][split],
            manifest["annotations"],
            indices,
            engine,
            args.batch,
        )
        split_features[split] = (x, y, a, seconds)
        np.savez_compressed(args.out / (split + ".npz"), features=x, labels=y, areas=a)
        print(split, x.shape, seconds, flush=True)
        if split == "validation":
            classes, coef = train_head(
                split_features["train"][0], split_features["train"][1], min_support=4
            )
            choices = []
            for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
                m = metrics(combine(x, text, classes, coef, weight), y, a, categories, classes)
                choices.append({"weight": weight, "top1": m["top1"], "macro_top1": m["macro_top1"]})
            best = max(choices, key=lambda r: (r["top1"], r["macro_top1"], -r["weight"]))
            np.savez_compressed(
                args.out / "head.npz",
                classes=classes,
                coefficients=coef,
                text_features=text,
                weight=best["weight"],
            )
            write_json(
                args.out / "frozen-head.json",
                {
                    "selected": best,
                    "validation": choices,
                    "selection_sha256": digest(selection),
                    "head_sha256": digest(args.out / "head.npz"),
                },
            )
    x, y, a, _ = split_features["test"]
    baseline = metrics(combine(x, text, classes, coef, 0), y, a, categories, classes)
    candidate = metrics(combine(x, text, classes, coef, best["weight"]), y, a, categories, classes)
    report = {
        "scope": "LVIS v1 oracle annotated region classification across all categories, not "
        "localization, federated detection AP or general recognition accuracy.",
        "selection_sha256": digest(selection),
        "model": MODELS["semantic"],
        "model_manifest_sha256": digest(model / "visual-manifest.json"),
        "software_sha256": digest(__file__),
        "images": sizes,
        "classes": len(categories),
        "trained_classes": len(classes),
        "train_regions": len(split_features["train"][1]),
        "validation": choices,
        "selected_weight": best["weight"],
        "baseline": baseline,
        "candidate": candidate,
        "split_feature_seconds": {k: v[3] for k, v in split_features.items()},
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "device": "CPU",
        "threads": args.threads,
    }
    write_json(args.out / "report.json", report)
    print("LVIS test baseline", baseline["top1"], "candidate", candidate["top1"], flush=True)


if __name__ == "__main__":
    main()
