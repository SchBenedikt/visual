"""Generate a known-text, high-resolution development fixture with spatial targets."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output_directory
    directory.mkdir(parents=True, exist_ok=True)
    width, height = 6000, 4000
    image = Image.new("RGB", (width, height), "#ecebe5")
    draw = ImageDraw.Draw(image)
    phrases = [
        (200, 190, 20, "BICYCLE REPAIR"),
        (1800, 800, 18, "FRESH FLOWERS"),
        (3440, 1350, 16, "CLOSED MONDAY"),
        (5230, 500, 14, "STATION EAST"),
        (230, 2600, 18, "COFFEE HOUSE"),
        (1880, 3460, 17, "BOOKS AND MAPS"),
        (3840, 3100, 16, "ANTIQUE CLOCKS"),
        (5300, 3650, 14, "MUSEUM NORTH"),
        (2200, 140, 94, "MARKET GUIDE"),
    ]
    targets = []
    for x, y, size, text in phrases:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
        box = draw.textbbox((x, y), text, font=font)
        draw.rectangle((box[0] - 5, box[1] - 5, box[2] + 5, box[3] + 5), fill="white")
        draw.text((x, y), text, font=font, fill="#0b1014")
        region = [
            (box[0] - 5) / width, (box[1] - 5) / height,
            (box[2] + 5) / width, (box[3] + 5) / height,
        ]
        targets.extend({"text": token, "region": region} for token in text.split())
    path = directory / "ocr-highres.png"
    image.save(path)
    manifest = {
        "protocol": "Synthetic development-only fixture, 19 known printed word occurrences.",
        "images": [{
            "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "targets": targets,
        }],
    }
    (directory / "ocr-synthetic-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
