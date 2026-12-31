"""Reproduce selected-word OCR diagnostics from frozen local image manifests.

Not a comprehensive OCR dataset; never interpret selected-word recall as
precision or as object-detector quality.
"""

import argparse
import hashlib
import json
import subprocess
import time
import unicodedata
from pathlib import Path

from PIL import Image, ImageOps

from visual_core import media


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if c.isalnum())


def match_selected(targets, words):
    """One word cannot satisfy multiple selected occurrences."""
    used = set()
    matches = []
    for target in targets:
        x1, y1, x2, y2 = target["region"]
        candidates = []
        for i, word in enumerate(words):
            if i in used or normalized(word["text"]) != normalized(target["text"]):
                continue
            box = word["box"]
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if x1 <= x <= x2 and y1 <= y <= y2:
                candidates.append((word["confidence"], i))
        if candidates:
            _, index = max(candidates)
            used.add(index)
            matches.append({"target": target["text"], "matched": True, "word": words[index]})
        else:
            matches.append({"target": target["text"], "matched": False})
    return matches


def evaluate(manifest, images, *, require_frozen_engine=False, include_raw=False):
    digest = hashlib.sha256(Path(media.__file__).read_bytes()).hexdigest()
    if require_frozen_engine and manifest.get("engine_sha256") != digest:
        raise ValueError("Frozen OCR engine digest differs")
    results = []
    for entry in manifest["images"]:
        # The file names are fixed by the trusted local manifest; never accept
        # an arbitrary remote URL or path traversal.
        name = Path(entry["file"])
        if name.name != entry["file"]:
            raise ValueError("Manifest image must be a local basename")
        path = images / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Image hash differs: {name}")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        start = time.perf_counter()
        baseline = media._ocr_pass(image, "eng", timeout=90)
        baseline_seconds = time.perf_counter() - start
        start = time.perf_counter()
        candidate = media.ocr(image, "eng")
        candidate_seconds = time.perf_counter() - start
        before = match_selected(entry["targets"], baseline)
        after = match_selected(entry["targets"], candidate["words"])
        summary = {
            "file": entry["file"],
            "sha256": entry["sha256"],
            "size": list(image.size),
            "source": entry.get("source"),
            "license": entry.get("license"),
            "selected_targets": len(entry["targets"]),
            "baseline_matched": sum(m["matched"] for m in before),
            "candidate_matched": sum(m["matched"] for m in after),
            "baseline_word_count": len(baseline),
            "candidate_word_count": len(candidate["words"]),
            "baseline_seconds": baseline_seconds,
            "candidate_seconds": candidate_seconds,
            "candidate_analysis": candidate["analysis"],
            "baseline_matches": before,
            "candidate_matches": after,
        }
        if include_raw:
            summary["baseline_words"] = baseline
            summary["candidate_words"] = candidate["words"]
            summary["candidate_hypotheses"] = candidate["hypotheses"]
        results.append(summary)
    version = subprocess.run(
        ["tesseract", "--version"], check=True, capture_output=True, text=True, timeout=5
    ).stdout.splitlines()[0]
    return {
        "protocol": manifest["protocol"],
        "baseline": "global-only Tesseract pass at 2400px maximum side, same local engine",
        "engine_sha256": digest,
        "tesseract": version,
        "configured_languages": "eng",
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-frozen-engine", action="store_true")
    parser.add_argument("--include-raw", action="store_true")
    args = parser.parse_args()
    result = evaluate(
        json.loads(args.manifest.read_text()),
        args.images,
        require_frozen_engine=args.require_frozen_engine,
        include_raw=args.include_raw,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["results"]:
        print(
            row["file"], f'{row["baseline_matched"]}/{row["selected_targets"]}',
            "->", f'{row["candidate_matched"]}/{row["selected_targets"]}',
        )


if __name__ == "__main__":
    main()
