"""Render actual oracle-crop predictions on previously documented public photos."""

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.train_region_probe import combine, digest, pixel_box
from visual_core.config import Settings
from visual_core.engine import Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    parser.add_argument(
        "--bold-font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    p = args.pilot
    if not (p / "report.json").exists():
        raise SystemExit("LVIS evaluation not complete")
    sel = json.loads((p / "selection.json").read_text())
    frozen = json.loads((p / "frozen-head.json").read_text())
    if (
        digest(p / "selection.json") != frozen["selection_sha256"]
        or digest(p / "head.npz") != frozen["head_sha256"]
    ):
        raise ValueError("Frozen experiment mismatch")
    ids = sorted(sel["categories"], key=int)
    cats = [sel["categories"][i]["name"].replace("_", " ") for i in ids]
    with np.load(p / "head.npz", allow_pickle=False) as h:
        classes, coeff, text, weight = (
            h["classes"],
            h["coefficients"],
            h["text_features"],
            float(h["weight"]),
        )
    engine = Engine(
        Settings(models=args.models, device="cpu", threads=6, tokens={"pilot": "x" * 32})
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    font_path = args.font
    bold_path = args.bold_font
    body = ImageFont.truetype(font_path, 20)
    small = ImageFont.truetype(font_path, 16)
    large = ImageFont.truetype(bold_path, 30)
    semi = ImageFont.truetype(bold_path, 21)

    def fit(draw, text, font, max_width):
        if draw.textlength(text, font=font) <= max_width:
            return text
        while text and draw.textlength(text + "…", font=font) > max_width:
            text = text[:-1]
        return text.rstrip() + "…"

    all_results = []
    for manifest, filename in [
        ("real-event-holdout-annotations.json", "dj-holdout.jpg"),
        ("source-specialization-fresh-event-annotations.json", "street-art.jpg"),
        ("real-event-annotations.json", "market.jpg"),
    ]:
        spec = next(
            r
            for r in json.load(open(root / "docs" / "benchmarks" / manifest))["images"]
            if r["file"] == filename
        )
        path = args.photos / filename
        if digest(path) != spec["sha256"]:
            raise ValueError("Photo checksum mismatch")
        targets = spec["targets"]
        result = []
        with Image.open(path) as src:
            with src.convert("RGB") as img:
                w, h = img.size
                normalized = []
                crops = []
                for target in targets:
                    rw, rh = spec["review_size"]
                    x1, y1, x2, y2 = target["box"]
                    box = [x1 / rw, y1 / rh, x2 / rw, y2 / rh]
                    normalized.append(box)
                    crops.append(
                        img.crop(pixel_box([box[0] * w, box[1] * h, box[2] * w, box[3] * h], w, h))
                    )
                features = engine._images(crops).cpu().numpy()
                b = combine(features, text, classes, coeff, 0).argmax(1)
                c = combine(features, text, classes, coeff, weight).argmax(1)
                shown = img.copy()
                shown.thumbnail((940, 680), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (1400, max(880, 155 + len(targets) * 98)), "#f2f5f8")
                d = ImageDraw.Draw(canvas)
                d.text(
                    (35, 24),
                    "Illustration: supervised region classification",
                    font=large,
                    fill="#142b43",
                )
                d.text(
                    (35, 64),
                    "Previously observed photo • provided annotation boxes, not automatic detection",
                    font=body,
                    fill="#405971",
                )
                sx, sy = 35, 105
                canvas.paste(shown, (sx, sy))
                for j, (target, box, crop, old, new) in enumerate(
                    zip(targets, normalized, crops, b, c, strict=True)
                ):
                    x1, y1, x2, y2 = [
                        box[0] * shown.width + sx,
                        box[1] * shown.height + sy,
                        box[2] * shown.width + sx,
                        box[3] * shown.height + sy,
                    ]
                    d.rectangle((x1, y1, x2, y2), outline="#00e0d1", width=4)
                    d.rounded_rectangle((x1, y1, x1 + 33, y1 + 30), radius=4, fill="#102f44")
                    d.text((x1 + 6, y1 + 3), str(j + 1), font=semi, fill="white")
                    yy = 105 + j * 98
                    xx = 1000
                    d.rounded_rectangle((xx, yy, 1365, yy + 87), radius=9, fill="white")
                    d.text(
                        (xx + 10, yy + 5),
                        fit(d, f"{j + 1}  " + target["object"], semi, 345),
                        font=semi,
                        fill="#142b43",
                    )
                    d.text(
                        (xx + 10, yy + 36),
                        fit(d, "Before: " + cats[int(old)], small, 345),
                        font=small,
                        fill="#405971",
                    )
                    d.text(
                        (xx + 10, yy + 60),
                        fit(d, "After:  " + cats[int(new)], small, 345),
                        font=small,
                        fill="#265b89",
                    )
                    result.append(
                        {
                            "annotation": target["object"],
                            "box": box,
                            "baseline": cats[int(old)],
                            "candidate": cats[int(new)],
                        }
                    )
                    crop.close()
                fy = sy + shown.height + 14
                for line in textwrap.wrap(
                    f"Photo: {spec['title']} — {spec['author']} | {spec['license']}. Annotated adaptation: CC BY-SA 4.0.",
                    width=100,
                ):
                    d.text((35, fy), line, font=small, fill="#32495f")
                    fy += 22
                d.text(
                    (35, fy),
                    f"Source: Wikimedia Commons • {filename} • actual LVIS head, weight {weight:g}",
                    font=small,
                    fill="#32495f",
                )
                canvas.save(out / (Path(filename).stem + "-region-probe.jpg"), quality=92)
                all_results.append(
                    {
                        "source": spec["source"],
                        "author": spec["author"],
                        "license": spec["license_url"],
                        "photo_sha256": spec["sha256"],
                        "rows": result,
                        "rendered": Path(filename).stem + "-region-probe.jpg",
                    }
                )
    (out / "illustration.json").write_text(
        json.dumps(
            {
                "scope": "Previously observed images, provided annotation boxes only; not independent test or automatic localization. No image identities inferred. All selected targets shown.",
                "head_sha256": digest(p / "head.npz"),
                "weight": weight,
                "images": all_results,
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
