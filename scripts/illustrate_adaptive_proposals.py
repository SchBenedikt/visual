"""Draw genuine paired held-out detections with licensed public-source attribution.

Selected largest/smallest F1 change and dense case, not a second random test.
Image pixels remain in a local output directory; don't redistribute without
individual image-license compliance.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.evaluate_adaptive_proposals import FLOOR, OPERATING
from scripts.evaluate_region_probe_detector import ANNOTATION_SHA
from scripts.illustrate_proposal_verifier import f1, label_color, select_cases
from scripts.train_region_probe import SHARD_HASHES, digest
from visual_core.taxonomy import object_id


def comparison_panel(
    original, predictions, title, size, font, subtitle, raw_mode=False, reference=False
):
    """Show every box; make actual adaptive additions legible above overlapping rows."""
    w, h = size
    image = original.copy()
    image.thumbnail((w - 12, h - 72), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (w, h), (12, 20, 30))
    ox, oy = (w - image.width) // 2, 66 + (h - 66 - image.height) // 2
    canvas.paste(image, (ox, oy))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.text((10, 7), title, fill="white", font=font(24))
    draw.text((10, 36), subtitle, fill=(180, 194, 209), font=font(16))
    for row in sorted(predictions, key=lambda r: (r.get("added", False), r.get("score", 1))):
        x1, y1, x2, y2 = row["box"]
        x1, x2 = ox + x1 * image.width, ox + x2 * image.width
        y1, y2 = oy + y1 * image.height, oy + y2 * image.height
        added = row.get("added", False)
        label = ("+ " if added else "") + row["label"]
        if raw_mode:
            color = (
                (247, 91, 220, 205)
                if added
                else ((83, 208, 154, 225) if reference else (150, 167, 193, 145))
            )
            draw.rectangle((x1, y1, x2, y2), outline=color, width=3 if added else 2)
            continue  # raw pool is dense: show all geometry without obscuring it by labels
        color = (247, 91, 220) if added else label_color(row["label"])
        draw.rectangle((x1, y1, x2, y2), outline=color, width=4 if added else 3)
        text = label + (f" {row['score']:.2f}" if "score" in row else "")
        bounds = draw.textbbox((0, 0), text, font=font(15))
        tw, th = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
        tx = max(ox, min(x1, ox + image.width - tw))
        ty = max(oy, y1 - th)
        draw.rectangle((tx, ty, tx + tw, ty + th), fill=(7, 12, 18), outline=color, width=1)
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
    images = {r["id"]: r for r in annotations["images"]}
    licenses = {r["id"]: r for r in annotations["licenses"]}
    labels = {object_id(c["name"]): c["name"] for c in annotations["categories"]}
    category = {c["id"]: c["name"] for c in annotations["categories"]}
    allowed = {i for i, r in images.items() if r["license"] in {4, 5, 7, 8}}
    manifest = json.loads((args.trial / "selection.json").read_text())
    report = json.loads((args.trial / "report.json").read_text())
    rows = json.loads((args.trial / "test-rows.json").read_text())
    analysis = {"images": report["test"]["image_counts"]}
    index = {r["image_id"]: r for r in manifest["splits"]["test"]}
    detections = {
        key: {r["image_id"]: r for r in rows[key]}
        for key in ("baseline", "candidate", "baseline_raw", "candidate_raw")
    }
    selected = [
        (reason, image_id, counts, False)
        for reason, (image_id, counts) in select_cases(analysis, allowed)
    ]
    raw_oracles = {
        key: report["test"]["ceilings"][key]["images"] for key in ("baseline_raw", "candidate_raw")
    }
    excluded = {item[1] for item in selected}
    eligible = set(index) - excluded
    if eligible:
        raw_id = max(
            eligible,
            key=lambda i: (
                raw_oracles["candidate_raw"][str(i)]["geometric"]
                - raw_oracles["baseline_raw"][str(i)]["geometric"],
                raw_oracles["candidate_raw"][str(i)]["class_aware"]
                - raw_oracles["baseline_raw"][str(i)]["class_aware"],
                -i,
            ),
        )
        raw_counts = {k: v[str(raw_id)] for k, v in raw_oracles.items()}
        selected.append(("largest raw geometry change", raw_id, raw_counts, True))
    args.out.mkdir(parents=True, exist_ok=True)

    def font(n):
        return ImageFont.truetype(args.font, n)

    cases = []
    for reason, image_id, counts, raw_mode in selected:
        source = images[image_id]
        ref = index[image_id]
        raw = table.slice(ref["row"], 1).to_pylist()[0]["image"]["bytes"]
        if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
            raise ValueError("Frozen capture changed")
        # A geometry gain may belong to a photo whose license does not
        # permit broad adapted-photo redistribution. In that case render the
        # actual archived coordinates on a neutral raster, never its pixels.
        use_pixels = image_id in allowed
        with (
            Image.open(io.BytesIO(raw)) as im,
            (
                im.convert("RGB") if use_pixels else Image.new("RGB", im.size, (34, 42, 56))
            ) as original,
        ):
            w, h = original.size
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
            modes = (
                (("Baseline raw proposals", "baseline_raw"), ("Adaptive raw pool", "candidate_raw"))
                if raw_mode
                else (
                    ("Existing uniform RT-DETR", "baseline"),
                    ("Adaptive detail research", "candidate"),
                )
            )
            for name, key in modes:
                baseline_raw_count = len(detections["baseline_raw"][image_id]["predictions"])
                preds = [
                    dict(
                        row,
                        label=labels[row["category"]],
                        added=(key == "candidate_raw" and i >= baseline_raw_count)
                        or (key == "candidate" and row.get("source") == "adaptive_detail"),
                    )
                    for i, row in enumerate(detections[key][image_id]["predictions"])
                    if row["score"] >= (FLOOR if raw_mode else OPERATING)
                ]
                if raw_mode:
                    item = counts[key]
                    subtitle = (
                        f"Oracle geometry {item['geometric']}/{item['gt']}   floor {FLOOR:.2f}"
                    )
                else:
                    tp, fp, fn = counts[key]
                    subtitle = f"TP {tp}   FP {fp}   FN {fn}   threshold {OPERATING:.2f}"
                if key == "candidate" and any(row["added"] for row in preds):
                    subtitle += "   (+ new box in magenta)"
                if raw_mode and key == "candidate_raw":
                    subtitle += "   extra boxes in magenta"
                outputs.append(
                    comparison_panel(
                        original, preds, name, (640, 560), font, subtitle, raw_mode=raw_mode
                    )
                )
            outputs.append(
                comparison_panel(
                    original,
                    ground,
                    "Official COCO boxes",
                    (640, 560),
                    font,
                    "Annotated instances; crowd boxes included",
                    raw_mode=raw_mode,
                    reference=True,
                )
            )
            if raw_mode:
                delta = counts["candidate_raw"]["geometric"] - counts["baseline_raw"]["geometric"]
                subtitle = f"oracle geometry change {delta:+d} matches"
                explanation = "Unfiltered .30 detection pools, not accepted observations; oracle uses annotation geometry."
                if not use_pixels:
                    explanation += " Source pixels omitted; actual boxes shown."
            else:
                delta = f1(counts["candidate"]) - f1(counts["baseline"])
                subtitle = f"F1 change {delta:+.3f}"
                explanation = (
                    "Actual frozen detector predictions; scores are not calibrated probabilities."
                )
            canvas = Image.new("RGB", (1920, 680), (12, 20, 30))
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (14, 9),
                f"COCO val2017 #{image_id} — {reason} — {subtitle}",
                font=font(25),
                fill="white",
            )
            draw.text(
                (14, 43),
                explanation,
                font=font(18),
                fill=(180, 194, 209),
            )
            for i, output in enumerate(outputs):
                canvas.paste(output, (i * 640, 71))
                output.close()
            license = licenses[source["license"]]
            draw.text(
                (14, 635),
                f"Source: {source['flickr_url']} | {license['name']}: {license['url']}",
                font=font(16),
                fill=(180, 194, 209),
            )
            draw.text(
                (14, 655),
                "Illustrative local adaptation, not a second independent sample. Production unchanged."
                if use_pixels
                else "Actual archived prediction and annotation coordinates only (CC BY 4.0 annotations); source photo not displayed.",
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
                    "mode": "raw_geometry_diagnostic" if raw_mode else "fixed_score_operational",
                    "photo_pixels_rendered": use_pixels,
                    "photo_source": source["flickr_url"],
                    "license": license,
                }
            )
    (args.out / "attribution.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
