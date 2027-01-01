"""Render actual paired detector predictions and official COCO annotations locally.

The three cases are selected by a deterministic post-test rule (not an additional
random holdout). Do not redistribute source images without their individual terms.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.evaluate_region_probe_detector import ANNOTATION_SHA
from scripts.train_region_probe import SHARD_HASHES, digest
from visual_core.taxonomy import object_id


def f1(counts):
    tp, fp, fn = counts
    return 2 * tp / max(1, 2 * tp + fp + fn)


def select_cases(analysis, allowed_ids):
    rows = [(int(i), row) for i, row in analysis["images"].items() if int(i) in allowed_ids]
    if len(rows) < 3:
        raise ValueError("Too few eligible individually licensed examples")

    def delta(item):
        _, row = item
        return f1(row["candidate"]) - f1(row["baseline"])

    best = max(rows, key=lambda x: (delta(x), -x[0]))
    worst = min((x for x in rows if x[0] != best[0]), key=lambda x: (delta(x), x[0]))
    dense = max(
        (x for x in rows if x[0] not in {best[0], worst[0]}),
        key=lambda x: (x[1]["baseline"][0] + x[1]["baseline"][2], -x[0]),
    )
    return [("largest F1 change", best), ("smallest F1 change", worst), ("dense example", dense)]


def label_color(label):
    raw = hashlib.sha256(label.encode()).digest()
    return tuple(60 + int(x) * 195 // 255 for x in raw[:3])


def panel(original, predictions, title, size, font, subtitle):
    w, h = size
    image = original.copy()
    image.thumbnail((w - 12, h - 72), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (w, h), (12, 20, 30))
    ox, oy = (w - image.width) // 2, 66 + (h - 66 - image.height) // 2
    canvas.paste(image, (ox, oy))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 7), title, fill="white", font=font(24))
    draw.text((10, 36), subtitle, fill=(180, 194, 209), font=font(16))
    # Draw lower ranked proposals first, retaining all score-filtered boxes.
    for row in sorted(predictions, key=lambda r: r.get("score", 1)):
        x1, y1, x2, y2 = row["box"]
        x1, x2 = ox + x1 * image.width, ox + x2 * image.width
        y1, y2 = oy + y1 * image.height, oy + y2 * image.height
        label = row["label"]
        col = label_color(label)
        draw.rectangle((x1, y1, x2, y2), outline=col, width=3)
        text = label + (f" {row['score']:.2f}" if "score" in row else "")
        box = draw.textbbox((0, 0), text, font=font(15))
        tw, th = box[2] - box[0] + 8, box[3] - box[1] + 6
        tx = max(ox, min(x1, ox + image.width - tw))
        ty = max(oy, y1 - th)
        draw.rectangle((tx, ty, tx + tw, ty + th), fill=(7, 12, 18), outline=col, width=1)
        draw.text((tx + 4, ty + 1), text, font=font(15), fill="white")
    image.close()
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    args = p.parse_args()
    if digest(args.val) != SHARD_HASHES["val"] or digest(args.annotations) != ANNOTATION_SHA:
        raise ValueError("Unverified public data")
    import pyarrow.parquet as pq

    table = pq.read_table(args.val)
    annotations = json.loads(args.annotations.read_text())
    category = {c["id"]: c["name"] for c in annotations["categories"]}
    labels = {object_id(name): name for name in category.values()}
    images = {r["id"]: r for r in annotations["images"]}
    licenses = {r["id"]: r for r in annotations["licenses"]}
    # Use only individually identified CC BY or CC BY-SA / CC0 / US government
    # photos allowing modification; originals remain local, attribution is printed.
    allowed = {i for i, r in images.items() if r["license"] in {4, 5, 7, 8}}
    analysis = json.loads((args.trial / "paired-analysis.json").read_text())
    manifest = json.loads((args.trial / "selection.json").read_text())
    report = json.loads((args.trial / "report.json").read_text())
    rows = json.loads((args.trial / "test-rows.json").read_text())
    index = {r["image_id"]: r for r in manifest["splits"]["test"]}
    b = {r["image_id"]: r for r in rows["baseline"]}
    c = {r["image_id"]: r for r in rows["candidate"]}
    args.out.mkdir(parents=True, exist_ok=True)
    cases = []

    def font(n):
        return ImageFont.truetype(args.font, n)

    for reason, (image_id, counts) in select_cases(analysis, allowed):
        source = images[image_id]
        ref = index[image_id]
        raw = table.slice(ref["row"], 1).to_pylist()[0]["image"]["bytes"]
        if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
            raise ValueError("Frozen capture changed")
        with Image.open(io.BytesIO(raw)) as im, im.convert("RGB") as original:
            w, h = original.size

            def filter_rows(rows, threshold):
                return [
                    dict(r, label=labels[r["category"]]) for r in rows if r["score"] >= threshold
                ]

            ground = []
            for ann in annotations["annotations"]:
                if ann["image_id"] == image_id:
                    x, y, aw, ah = ann["bbox"]
                    label = category[ann["category_id"]] + (
                        " [crowd]" if ann.get("iscrowd") else ""
                    )
                    ground.append(
                        {"box": [x / w, y / h, (x + aw) / w, (y + ah) / h], "label": label}
                    )
            outputs = []
            for name, key, threshold in [
                ("RT-DETR baseline", "baseline", report["baseline_threshold"]),
                ("Learned proposal rank", "candidate", report["frozen"]["rule"]["threshold"]),
            ]:
                rec = (b if key == "baseline" else c)[image_id]
                tp, fp, fn = counts[key]
                subtitle = f"TP {tp}   FP {fp}   FN {fn}   threshold {threshold:.2f}"
                outputs.append(
                    panel(
                        original,
                        filter_rows(rec["predictions"], threshold),
                        name,
                        (640, 560),
                        font,
                        subtitle,
                    )
                )
            outputs.append(
                panel(
                    original,
                    ground,
                    "COCO annotated reference",
                    (640, 560),
                    font,
                    "Official boxes; crowd labels shown",
                )
            )
            license = licenses[source["license"]]
            canvas = Image.new("RGB", (1920, 680), (12, 20, 30))
            draw = ImageDraw.Draw(canvas)
            delta = f1(counts["candidate"]) - f1(counts["baseline"])
            draw.text(
                (14, 9),
                f"COCO val2017 #{image_id} — {reason} — F1 change {delta:+.3f}",
                font=font(25),
                fill="white",
            )
            draw.text(
                (14, 43),
                "Actual frozen predictions; scores are model/ranking scores, not calibrated probabilities.",
                font=font(18),
                fill=(180, 194, 209),
            )
            for i, out in enumerate(outputs):
                canvas.paste(out, (i * 640, 71))
                out.close()
            draw.text(
                (14, 635),
                f"Source: {source['flickr_url']} | {license['name']}: {license['url']}",
                font=font(16),
                fill=(180, 194, 209),
            )
            draw.text(
                (14, 655),
                "Local annotated adaptation for evaluation; case selection is deliberately illustrative, not a random new test.",
                font=font(16),
                fill=(180, 194, 209),
            )
            filename = f"{image_id}-{reason.replace(' ', '-')}.jpg"
            canvas.save(args.out / filename, quality=92, optimize=True)
            canvas.close()
            cases.append(
                {
                    "image_id": image_id,
                    "reason": reason,
                    "file": filename,
                    "counts": counts,
                    "photo_source": source["flickr_url"],
                    "license": license,
                }
            )
    (args.out / "attribution.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
