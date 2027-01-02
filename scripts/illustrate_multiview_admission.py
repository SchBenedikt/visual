"""Render representative real held-out prediction comparisons (no source photos in repo)."""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scripts.illustrate_adaptive_proposals import comparison_panel
from scripts.illustrate_proposal_verifier import f1, select_cases
from scripts.train_multiview_admission import BASE_THRESHOLD
from scripts.train_region_probe import write_json
from visual_core.taxonomy import object_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument(
        "--rf-trial", type=Path, help="Illustrate the frozen replacement model comparison instead"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--attribution", type=Path, help="Verified original-photo creator, title and license links"
    )
    p.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    args = p.parse_args()
    annotations = json.loads(args.annotations.read_text())
    attribution = json.loads(args.attribution.read_text()) if args.attribution else {}
    category = {c["id"]: c["name"] for c in annotations["categories"]}
    labels = {object_id(name): name for name in category.values()}
    images = {r["id"]: r for r in annotations["images"]}
    licenses = {r["id"]: r for r in annotations["licenses"]}
    # Genuine source images with individual licenses permitting adaptations.
    allowed = {i for i, r in images.items() if r["license"] in {4, 5, 7, 8}}
    report = json.loads((args.trial / "report.json").read_text())
    selection = json.loads((args.trial / "selection.json").read_text())
    groups = {r["image_id"]: r for r in selection["splits"]["test"]}
    choice = json.loads((args.trial / "frozen-choice.json").read_text())["selection"]
    rows = json.loads((args.trial / "test-predictions.json").read_text())
    candidate_title = "Learned multiview research"
    candidate_threshold = choice["candidate"]["threshold"]
    if args.rf_trial:
        report = json.loads((args.rf_trial / "report.json").read_text())
        rule = json.loads((args.rf_trial / "frozen-choice.json").read_text())["choice"]
        rf_rows = json.loads((args.rf_trial / "test-rows.json").read_text())
        rows = {"baseline": rows["baseline"], "candidate": rf_rows[rule["view"]]}
        candidate_title = "Native RF-DETR replacement"
        candidate_threshold = rule["threshold"]
    detections = {k: {r["image_id"]: r for r in rows[k]} for k in ("baseline", "candidate")}
    cases = []
    args.out.mkdir(parents=True, exist_ok=True)

    def font(n):
        return ImageFont.truetype(args.font, n)

    selected = select_cases({"images": report["test"]["image_counts"]}, allowed)
    selected_ids = {image_id for _, (image_id, _) in selected}
    # Include independently verified creator examples not already selected.
    for i in sorted(int(key) for key in attribution):
        if i in groups and i in allowed and i not in selected_ids:
            selected.append(
                ("verified source example", (i, report["test"]["image_counts"][str(i)]))
            )
    for reason, (image_id, counts) in selected:
        raw = (args.captures / f"{image_id}.image").read_bytes()
        if hashlib.sha256(raw).hexdigest() != groups[image_id]["sha256"]:
            raise ValueError("Frozen capture changed")
        source = images[image_id]
        license = licenses[source["license"]]
        verified = attribution.get(str(image_id))
        pixels = bool(
            verified
            and verified.get("creator")
            and verified.get("title")
            and verified.get("source")
            and verified.get("license") == license["url"].replace("http:", "https:")
        ) or source["license"] in {7, 8}
        with (
            Image.open(io.BytesIO(raw)) as im,
            im.convert("RGB") if pixels else Image.new("RGB", im.size, (34, 42, 56)) as original,
        ):
            w, h = original.size
            ground = []
            for ann in annotations["annotations"]:
                if ann["image_id"] == image_id:
                    x, y, aw, ah = ann["bbox"]
                    ground.append(
                        {
                            "box": [x / w, y / h, (x + aw) / w, (y + ah) / h],
                            "label": category[ann["category_id"]]
                            + (" [crowd]" if ann.get("iscrowd") else ""),
                        }
                    )
            panels = []
            for title, key, threshold in (
                ("Existing tiled RT-DETR", "baseline", BASE_THRESHOLD),
                (candidate_title, "candidate", candidate_threshold),
            ):
                preds = [
                    dict(
                        r,
                        label=labels[r["category"]],
                        added=key == "candidate" and r.get("source") == "fine",
                    )
                    for r in detections[key][image_id]["predictions"]
                    if r["score"] >= threshold
                ]
                tp, fp, fn = counts[key]
                panels.append(
                    comparison_panel(
                        original,
                        preds,
                        title,
                        (640, 560),
                        font,
                        f"TP {tp}   FP {fp}   FN {fn}   rank threshold {threshold:.2f}",
                    )
                )
            panels.append(
                comparison_panel(
                    original,
                    ground,
                    "Official COCO reference",
                    (640, 560),
                    font,
                    "Annotated instances; crowd included",
                )
            )
            canvas = Image.new("RGB", (1920, 730), (12, 20, 30))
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
                (
                    "Actual frozen model predictions; scores are native ranks, not probabilities."
                    if args.rf_trial
                    else "Actual frozen detector predictions; fine-crop boxes magenta; scores are ranks, not probabilities."
                )
                + ("" if pixels else " Source pixels omitted."),
                font=font(18),
                fill=(180, 194, 209),
            )
            for i, panel in enumerate(panels):
                canvas.paste(panel, (640 * i, 71))
                panel.close()
            draw.text(
                (14, 635),
                (
                    f"Photo: {verified['title']} by {verified['creator']} | {verified['source']} | {verified['license']}"
                    if verified and pixels
                    else f"Source metadata: {source['flickr_url']} | {license['name']}: {license['url']}"
                ),
                font=font(15),
                fill=(180, 194, 209),
            )
            draw.text(
                (14, 658),
                (
                    "Adapted by adding detection and annotation overlays; illustrative selection, not another independent test. Production unchanged."
                    if pixels
                    else "Creator attribution unavailable: actual archived prediction/annotation coordinates only on neutral raster. No source pixels redistributed."
                ),
                font=font(15),
                fill=(180, 194, 209),
            )
            if source["license"] == 5:
                draw.text(
                    (14, 680),
                    "Adaptation shared under the same CC BY-SA license as the source photo.",
                    font=font(15),
                    fill=(180, 194, 209),
                )
            filename = f"{image_id}-{reason.replace(' ', '-')}.jpg"
            canvas.save(args.out / filename, quality=90, optimize=True)
            canvas.close()
        cases.append(
            {
                "image_id": image_id,
                "reason": reason,
                "file": filename,
                "source": source["flickr_url"],
                "license": license,
                "creator_attribution": verified if pixels else None,
                "source_pixels_shown": pixels,
                "attribution_note": "Original verified attribution included where available; otherwise neutral coordinate rendering without source pixels.",
                "counts": counts,
                "source_sha256": groups[image_id]["sha256"],
            }
        )
    write_json(
        args.out / "illustrations-reference.json",
        {
            "scope": "Deterministically selected largest/smallest F1 change and dense case among individually licensed test photos. Actual predictions, no manually corrected detection boxes.",
            "cases": cases,
        },
    )


if __name__ == "__main__":
    main()
