"""Reacquire the diagnostic inputs; no downloading of private user media."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

COCO_REVISION = "cf0b22332314a937e9dc8a1957b21725430bb41d"
COCO_URL = f"https://huggingface.co/datasets/detection-datasets/coco/resolve/{COCO_REVISION}/data/val-00000-of-00002-c4f2e391ee4aba11.parquet"
PLACES = "dpdl-benchmark/Places365-Validation"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--places-result", type=Path)
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    if args.places_result is None:
        p = args.target / "coco-val.parquet"
        with urlopen(COCO_URL, timeout=120) as r, p.open("wb") as w:
            while chunk := r.read(1024 * 1024):
                w.write(chunk)
        return
    original = json.loads(args.places_result.read_text())
    samples = []
    for record in original["records"]:
        i = record["row"]
        params = urlencode(
            {"dataset": PLACES, "config": "default", "split": "train", "offset": i, "length": 1}
        )
        row = json.load(
            urlopen("https://datasets-server.huggingface.co/rows?" + params, timeout=30)
        )["rows"][0]
        if row["row_idx"] != i:
            raise RuntimeError("Dataset viewer changed")
        fname = f"{i}.jpg"
        with urlopen(row["row"]["image"]["src"], timeout=30) as r:
            data = r.read(10 * 1024 * 1024 + 1)
        if len(data) > 10 * 1024 * 1024:
            raise RuntimeError("Image too large")
        (args.target / fname).write_bytes(data)
        samples.append(
            {"row": i, "file": fname, "label": record["label"], "category": record["category"]}
        )
    (args.target / "manifest.json").write_text(
        json.dumps({"dataset": PLACES, "seed": original["seed"], "samples": samples}, indent=2)
    )


if __name__ == "__main__":
    main()
