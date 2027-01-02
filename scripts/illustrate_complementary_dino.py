"""Illustrate actual held-out outcomes on individually licensed COCO pictures.

No network, no source image distribution in the repository. Selection is an
illustrative post-hoc best/worst/dense view, not a second validation dataset.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.evaluate_complementary_dino import OPERATING
from scripts.evaluate_region_probe_detector import ANNOTATION_SHA
from scripts.illustrate_adaptive_proposals import comparison_panel
from scripts.illustrate_proposal_verifier import f1, select_cases
from scripts.train_region_probe import SHARD_HASHES, digest
from visual_core.taxonomy import object_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--trial", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    args = p.parse_args()
    if digest(args.val) != SHARD_HASHES["val"] or digest(args.annotations) != ANNOTATION_SHA:
        raise ValueError("Unverified public data")
    import pyarrow.parquet as pq

    table = pq.read_table(args.val)
    annotation_data = json.loads(args.annotations.read_text())
    images = {r["id"]: r for r in annotation_data["images"]}
    licenses = {r["id"]: r for r in annotation_data["licenses"]}
    labels = {object_id(c["name"]): c["name"] for c in annotation_data["categories"]}
    categories = {c["id"]: c["name"] for c in annotation_data["categories"]}
    eligible = {i for i, r in images.items() if r["license"] in {4, 5, 7, 8}}
    report = json.loads((args.trial / "report.json").read_text())
    selection = json.loads((args.trial / "selection.json").read_text())
    groups = {
        split: {r["image_id"]: r for r in captures}
        for split, captures in selection["splits"].items()
    }
    detections = {}
    for split in groups:
        rows = json.loads((args.trial / f"{split}-rows.json").read_text())
        detections[split] = {
            key: {r["image_id"]: r for r in rows[key]} for key in ("baseline", "candidate")
        }
    cases = []
    for split in ("test", "validation"):
        permitted = set(groups[split]) if split == "test" else eligible
        selected = select_cases({"images": report[split]["image_counts"]}, permitted)
        cases.extend(
            (split, reason, image_id, counts) for reason, (image_id, counts) in selected[:2]
        )
    dense = next(
        (
            entry
            for entry in select_cases({"images": report["test"]["image_counts"]}, eligible)
            if entry[0] == "dense example"
        ),
        None,
    )
    if dense is not None:
        cases.append(("test", dense[0], dense[1][0], dense[1][1]))
    args.out.mkdir(parents=True, exist_ok=True)

    def font(n):
        return ImageFont.truetype(args.font, n)

    archive = []
    for split, reason, image_id, counts in cases:
        source = images[image_id]
        ref = groups[split][image_id]
        raw = table.slice(ref["row"], 1).to_pylist()[0]["image"]["bytes"]
        if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
            raise ValueError("Frozen capture changed")
        use_pixels = image_id in eligible
        with (
            Image.open(io.BytesIO(raw)) as im,
            (
                im.convert("RGB") if use_pixels else Image.new("RGB", im.size, (34, 42, 56))
            ) as original,
        ):
            w, h = original.size
            ground = []
            for ann in annotation_data["annotations"]:
                if ann["image_id"] == image_id:
                    x, y, aw, ah = ann["bbox"]
                    ground.append(
                        {
                            "box": [x / w, y / h, (x + aw) / w, (y + ah) / h],
                            "label": categories[ann["category_id"]]
                            + (" [crowd]" if ann.get("iscrowd") else ""),
                        }
                    )
            panels = []
            for key, title in (
                ("baseline", "Existing tiled RT-DETR"),
                ("candidate", "Complementary DINO research"),
            ):
                predictions = [
                    dict(
                        row,
                        label=labels[row["category"]],
                        added=key == "candidate" and row.get("source", "").startswith("dino_"),
                    )
                    for row in detections[split][key][image_id]["predictions"]
                    if row["score"] >= OPERATING
                ]
                tp, fp, fn = counts[key]
                subtitle = f"TP {tp}   FP {fp}   FN {fn}   threshold {OPERATING:.2f}"
                if key == "candidate":
                    subtitle += "   (+ DINO box in magenta)"
                panels.append(
                    comparison_panel(original, predictions, title, (640, 560), font, subtitle)
                )
            panels.append(
                comparison_panel(
                    original,
                    ground,
                    "Official COCO boxes",
                    (640, 560),
                    font,
                    "Annotated instances; crowd boxes included",
                    reference=True,
                )
            )
            canvas = Image.new("RGB", (1920, 680), (12, 20, 30))
            draw = ImageDraw.Draw(canvas)
            delta = f1(counts["candidate"]) - f1(counts["baseline"])
            draw.text(
                (14, 9),
                f"COCO val2017 #{image_id} — {split} — {reason} — F1 change {delta:+.3f}",
                font=font(25),
                fill="white",
            )
            draw.text(
                (14, 43),
                "Actual frozen predictions; source raw scores are not calibrated probabilities. Production unchanged.",
                font=font(18),
                fill=(180, 194, 209),
            )
            for i, panel in enumerate(panels):
                canvas.paste(panel, (i * 640, 71))
                panel.close()
            license = licenses[source["license"]]
            draw.text(
                (14, 635),
                f"Source: {source['flickr_url']} | {license['name']}: {license['url']}",
                font=font(16),
                fill=(180, 194, 209),
            )
            draw.text(
                (14, 655),
                "Illustrative adapted photograph, not a second independent sample. Original source/licence shown."
                if use_pixels
                else "Actual archived coordinates only (CC BY 4.0 annotations); source photo omitted because license is restrictive.",
                font=font(16),
                fill=(180, 194, 209),
            )
            filename = f"{split}-{image_id}-{reason.replace(' ', '-')}.jpg"
            canvas.save(args.out / filename, quality=92, optimize=True)
            canvas.close()
            archive.append(
                {
                    "image_id": image_id,
                    "split": split,
                    "reason": reason,
                    "file": filename,
                    "counts": counts,
                    "photo_source": source["flickr_url"],
                    "license": license,
                    "photo_pixels_rendered": use_pixels,
                }
            )
    (args.out / "attribution.json").write_text(json.dumps(archive, indent=2) + "\n")
    print(json.dumps(archive, indent=2))


if __name__ == "__main__":
    main()
