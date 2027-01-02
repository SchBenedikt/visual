"""Download only verified, pinned public bulk study inputs (no model code execution)."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from scripts.train_region_probe import digest

BASE = Path(__file__).resolve().parents[1]
GIB = 1024**3
DATA = {
    "data/val.parquet": (
        "https://huggingface.co/datasets/detection-datasets/coco/resolve/cf0b22332314a937e9dc8a1957b21725430bb41d/data/val-00001-of-00002-7af5414a3b178949.parquet",
        403728505,
        "fa7fcf60b688c5555b92778ca9654da9400c72d1612b09f3a094a18266e8d859",
    ),
    "data/instances_val2017.json": (
        "https://huggingface.co/datasets/merve/coco/resolve/9e50abcdc1361852f34841af4939cbcd2d37c92f/annotations/instances_val2017.json",
        19987840,
        "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f",
    ),
}


def acquire(root, relative, url, size, expected, verify_only=False):
    p = root / relative
    if p.is_file() and (size is None or p.stat().st_size == size) and digest(p) == expected:
        return
    if verify_only:
        raise ValueError(f"Missing or corrupt input: {relative}")
    if shutil.disk_usage(root).free < 15 * GIB + (size or GIB):
        raise RuntimeError("Not enough staging volume capacity")
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix(p.suffix + ".part")
    if part.is_file() and size is not None and part.stat().st_size > size:
        raise ValueError(f"Unexpected oversized partial file: {relative}")
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--retry",
            "3",
            "--connect-timeout",
            "20",
            "--max-time",
            "1800",
            "--limit-rate",
            "8M",
            "--continue-at",
            "-",
            "--output",
            str(part),
            url,
        ],
        check=True,
    )
    if (size is not None and part.stat().st_size != size) or digest(part) != expected:
        raise ValueError(f"Checksum/size mismatch; partial kept for diagnosis: {relative}")
    part.replace(p)
    print(f"Verified {relative}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    pins = json.loads((BASE / "docs/benchmarks/bulk-native/model-pins.json").read_text())
    if sum(f["size"] for item in pins.values() for f in item["files"].values()) > 6 * GIB:
        raise RuntimeError("Model budget exceeded")
    for key, (url, size, expected) in DATA.items():
        acquire(root, key, url, size, expected, args.verify_only)
    for repo, item in pins.items():
        dest = Path("models") / repo.split("/")[-1]
        for name, info in item["files"].items():
            if Path(name).name != name:
                raise ValueError("Invalid model input filename")
            acquire(
                root,
                dest / name,
                f"https://huggingface.co/{repo}/resolve/{item['revision']}/{name}",
                info["size"],
                info["sha256"],
                args.verify_only,
            )
        manifest = root / dest / "visual-manifest.json"
        if args.verify_only:
            if json.loads(manifest.read_text()) != item:
                raise ValueError("Local model manifest differs")
        else:
            tmp = manifest.with_suffix(".tmp")
            tmp.write_text(json.dumps(item, indent=2))
            tmp.replace(manifest)
    rf = json.loads(
        (BASE / "docs/benchmarks/multiview-admission/rf-detr/model-manifest.json").read_text()
    )
    for name, expected in rf["sha256"].items():
        if Path(name).name != name:
            raise ValueError("Invalid RF model filename")
        acquire(
            root,
            Path("models/rf-detr-large") / name,
            f"https://huggingface.co/{rf['source']}/resolve/{rf['revision']}/{name}",
            None,
            expected,
            args.verify_only,
        )
    print("All public dataset and exact model inputs verified")


if __name__ == "__main__":
    main()
