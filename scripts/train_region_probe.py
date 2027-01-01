"""Experimental supervised region classifier; no production model is changed.

Run with local, verified Visual semantic weights and the pinned public COCO
parquet shards. Oracle boxes isolate semantic errors from localization errors.
The train/validation/test assignment is fixed before inference.
"""

import argparse
import hashlib
import io
import json
import math
import random
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image

from visual_core.model_registry import MODELS, verify
from visual_core.source_specialization import COCO_NAMES

SEED = 20270101
SHARD_HASHES = {
    "train": "7988824fcc230c9c2e827d06d4c3e8c38a4bb568c2a88caa4a36174c35c8c9dc",
    "val": "fa7fcf60b688c5555b92778ca9654da9400c72d1612b09f3a094a18266e8d859",
}


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def known_ids(docs):
    ids = set()
    for path in docs.rglob("*.json"):
        if "coco" not in path.name and path.name != "multiscale-diagnostic.json":
            continue
        data = json.loads(path.read_text())
        for key in ("image_ids", "excluded_image_ids"):
            ids.update(x for x in data.get(key, []) if type(x) is int)
    return ids


def fingerprint(image):
    """Simple near-duplicate screen, not proof of capture-group independence."""
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits((gray[:, 1:] > gray[:, :-1]).flatten()).tobytes(), "big")


def choose_images(paths, sizes, excluded, seed=SEED):
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    used_ids = set(excluded)
    used_hashes = set()
    used_fingerprints = []
    selected = {}
    for shard, splits in [("train", ("train",)), ("val", ("validation", "test"))]:
        with pq.ParquetFile(paths[shard]) as parquet:
            ids = parquet.read(columns=["image_id"])["image_id"].to_pylist()
            order = list(range(len(ids)))
            rng.shuffle(order)
            # Load only the named immutable shard; process the fixed randomized order.
            table = parquet.read()
            cursor = 0
            for split in splits:
                rows = []
                while len(rows) < sizes[split] and cursor < len(order):
                    index = order[cursor]
                    cursor += 1
                    if ids[index] in used_ids:
                        continue
                    row = table.slice(index, 1).to_pylist()[0]
                    raw = row["image"]["bytes"]
                    sha = hashlib.sha256(raw).hexdigest()
                    if sha in used_hashes:
                        continue
                    with Image.open(io.BytesIO(raw)) as im:
                        if im.size != (row["width"], row["height"]):
                            raise ValueError("Unexpected image dimensions")
                        dhash = fingerprint(im)
                    if any((dhash ^ old).bit_count() <= 4 for old in used_fingerprints):
                        continue
                    used_ids.add(ids[index])
                    used_hashes.add(sha)
                    used_fingerprints.append(dhash)
                    rows.append(
                        {
                            "row": index,
                            "image_id": ids[index],
                            "sha256": sha,
                            "dhash": f"{dhash:016x}",
                        }
                    )
                if len(rows) != sizes[split]:
                    raise ValueError("Insufficient independent image rows")
                selected[split] = rows
    return selected


def pixel_box(box, width, height, pad=0.1):
    x1, y1, x2, y2 = box
    if not all(math.isfinite(x) for x in box) or x1 >= x2 or y1 >= y2:
        raise ValueError("Invalid annotation box")
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return (
        max(0, math.floor(x1 - dx)),
        max(0, math.floor(y1 - dy)),
        min(width, math.ceil(x2 + dx)),
        min(height, math.ceil(y2 + dy)),
    )


def train_head(features, labels, min_support=5, regularization=1.0):
    """Class-balanced regularized linear least squares on normalized features."""
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=len(COCO_NAMES))
    classes = np.flatnonzero(counts >= min_support)
    if len(classes) < 2:
        raise ValueError("Insufficient classes")
    use = np.isin(labels, classes)
    x = np.asarray(features[use], dtype=np.float64)
    x = np.column_stack((x, np.ones(len(x))))
    target = (labels[use, None] == classes[None, :]).astype(np.float64)
    weights = np.sqrt(np.mean(counts[classes]) / counts[labels[use]])
    x *= np.sqrt(weights[:, None])
    target *= np.sqrt(weights[:, None])
    penalty = np.eye(x.shape[1]) * regularization
    penalty[-1, -1] = 0.001
    coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ target)
    return classes, coefficients


def combine(features, text_features, classes, coefficients, weight):
    """Standardize each separate model's relative scores; unseen classes retain zero-shot."""
    baseline = features @ text_features.T
    z = (baseline - baseline.mean(1, keepdims=True)) / np.maximum(
        baseline.std(1, keepdims=True), 1e-8
    )
    if weight == 0:
        return z
    supervised = np.column_stack((features, np.ones(len(features)))) @ coefficients
    supervised = (supervised - supervised.mean(1, keepdims=True)) / np.maximum(
        supervised.std(1, keepdims=True), 1e-8
    )
    result = z.copy()
    result[:, classes] = (1 - weight) * z[:, classes] + weight * supervised
    return result


def metrics(scores, labels, sizes):
    prediction = scores.argmax(1)
    right = prediction == labels
    support = np.bincount(labels, minlength=len(COCO_NAMES))
    correct = np.bincount(labels[right], minlength=len(COCO_NAMES))
    strata = {}
    for label, selection in (
        ("small", sizes < 32**2),
        ("medium", (sizes >= 32**2) & (sizes < 96**2)),
        ("large", sizes >= 96**2),
    ):
        strata[label] = {
            "n": int(selection.sum()),
            "correct": int(right[selection].sum()),
            "accuracy": float(right[selection].mean()) if selection.any() else None,
        }
    return {
        "n": len(labels),
        "correct": int(right.sum()),
        "top1": float(right.mean()),
        "macro_top1": float(np.mean(correct[support > 0] / support[support > 0])),
        "size": strata,
        "classes": {
            COCO_NAMES[i]: {"n": int(support[i]), "correct": int(correct[i])}
            for i in np.flatnonzero(support)
        },
    }


def embed_split(path, groups, engine, batch_size):
    import pyarrow.parquet as pq

    start = time.perf_counter()
    table = pq.read_table(path)
    crops, labels, areas, features = [], [], [], []

    def flush():
        if crops:
            features.append(engine._images(crops).cpu().numpy())
            for img in crops:
                img.close()
            crops.clear()

    for index, group in enumerate(groups, 1):
        row = table.slice(group["row"], 1).to_pylist()[0]
        if (
            row["image_id"] != group["image_id"]
            or hashlib.sha256(row["image"]["bytes"]).hexdigest() != group["sha256"]
        ):
            raise ValueError("Frozen image mismatch")
        with Image.open(io.BytesIO(row["image"]["bytes"])) as original:
            with original.convert("RGB") as image:
                objects = row["objects"]
                for cat, box, area in zip(
                    objects["category"], objects["bbox"], objects["area"], strict=True
                ):
                    if not 0 <= cat < len(COCO_NAMES):
                        raise ValueError("Unknown class")
                    bounds = pixel_box(box, *image.size)
                    if bounds[2] - bounds[0] < 2 or bounds[3] - bounds[1] < 2:
                        continue
                    crops.append(image.crop(bounds))
                    labels.append(cat)
                    areas.append(area)
                    if len(crops) >= batch_size:
                        flush()
        if index % 20 == 0:
            print(
                f"{index}/{len(groups)} images; {len(labels)} labeled regions; "
                f"{time.perf_counter() - start:.1f}s",
                flush=True,
            )
    flush()
    return np.concatenate(features), np.array(labels), np.array(areas), time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-images", type=int, default=240)
    parser.add_argument("--validation-images", type=int, default=60)
    parser.add_argument("--test-images", type=int, default=100)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    paths = {"train": args.train, "val": args.val}
    for key, path in paths.items():
        if digest(path) != SHARD_HASHES[key]:
            raise ValueError("Pinned public shard checksum mismatch")
    models = verify(args.models, "semantic")
    size = {
        "train": args.train_images,
        "validation": args.validation_images,
        "test": args.test_images,
    }
    if min(size.values()) < 1:
        raise ValueError("All splits must be nonempty")
    excluded = known_ids(Path(__file__).resolve().parents[1] / "docs")
    manifest = {
        "schema": "visual-region-probe-v1",
        "seed": SEED,
        "shards": SHARD_HASHES,
        "known_excluded_ids": sorted(excluded),
        "categories": COCO_NAMES,
        "splits": choose_images(paths, size, excluded),
    }
    manifest_path = args.out / "selection.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Previously frozen selection differs")
    else:
        write_json(manifest_path, manifest)
    from visual_core.config import Settings
    from visual_core.engine import Engine

    engine = Engine(
        Settings(models=args.models, tokens={"pilot": "x" * 32}, threads=args.threads, device="cpu")
    )
    print("Frozen selection", digest(manifest_path), flush=True)
    text = engine._text_features(["a photo of a " + name for name in COCO_NAMES]).cpu().numpy()
    feature = {}
    for split in ("train", "validation", "test"):
        datafile = args.out / (split + ".npz")
        # No cache reuse across runs; file is an auditable intermediate only.
        x, y, a, seconds = embed_split(
            paths["train" if split == "train" else "val"],
            manifest["splits"][split],
            engine,
            args.batch,
        )
        np.savez_compressed(datafile, features=x, labels=y, areas=a)
        feature[split] = (x, y, a, seconds)
        print(split, x.shape, seconds, flush=True)
        if split == "validation":
            train_x, train_y, _, _ = feature["train"]
            classes, coefficients = train_head(train_x, train_y)
            choices = []
            for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
                info = metrics(combine(x, text, classes, coefficients, weight), y, a)
                choices.append(
                    {"weight": weight, "top1": info["top1"], "macro_top1": info["macro_top1"]}
                )
            best = max(choices, key=lambda row: (row["top1"], row["macro_top1"], -row["weight"]))
            # Freeze the candidate before the test split is read for inference.
            np.savez_compressed(
                args.out / "head.npz",
                classes=classes,
                coefficients=coefficients,
                text_features=text,
                weight=best["weight"],
            )
            write_json(
                args.out / "frozen-head.json",
                {
                    "validation": choices,
                    "selected": best,
                    "head_sha256": digest(args.out / "head.npz"),
                    "manifest_sha256": digest(manifest_path),
                },
            )
    x, y, a, _ = feature["test"]
    baseline = metrics(combine(x, text, classes, coefficients, 0), y, a)
    candidate = metrics(combine(x, text, classes, coefficients, best["weight"]), y, a)
    report = {
        "scope": "Oracle COCO region classification only; NOT detection, open vocabulary, "
        "precision/recall, mAP, or representative independent real-world assessment.",
        "selection_sha256": digest(manifest_path),
        "model": MODELS["semantic"],
        "model_manifest_sha256": digest(models / "visual-manifest.json"),
        "software_sha256": digest(__file__),
        "images": size,
        "train_class_support": dict(
            zip(
                COCO_NAMES,
                np.bincount(feature["train"][1], minlength=len(COCO_NAMES)).astype(int).tolist(),
            )
        ),
        "trained_classes": [COCO_NAMES[i] for i in classes],
        "validation": choices,
        "selected_weight": best["weight"],
        "baseline": baseline,
        "candidate": candidate,
        "split_feature_seconds": {k: v[3] for k, v in feature.items()},
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "device": "CPU",
        "threads": args.threads,
    }
    write_json(args.out / "report.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "images",
                    "validation",
                    "selected_weight",
                    "split_feature_seconds",
                    "peak_rss_bytes",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    print("test baseline", baseline["top1"], "candidate", candidate["top1"], flush=True)


if __name__ == "__main__":
    main()
