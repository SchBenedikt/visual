"""Illustrate actual corroborated default-overlay boxes; only verified source pixels reused."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.analyze_integrated_visibility import official_matches
from scripts.illustrate_adaptive_proposals import comparison_panel
from scripts.illustrate_proposal_verifier import f1
from scripts.train_region_probe import write_json
from visual_core.rf_corroboration_research import promote
from visual_core.taxonomy import CATEGORIES, object_id
from visual_web.visualization import visible_localized


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument("--attribution", type=Path, required=True)
    p.add_argument("--which", choices=("candidate", "direct"), default="candidate")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--font", default="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    args = p.parse_args()
    ann = json.loads(args.annotations.read_text())
    rows = json.loads((args.trial / "test-rows.json").read_text())
    result = json.loads((args.trial / "report.json").read_text())["test"]
    head = {k: np.asarray(v) for k, v in json.loads((args.trial / "head.json").read_text()).items()}
    choice = json.loads((args.trial / "frozen-choice.json").read_text())["choice"][args.which]
    for row in rows:
        row["candidate"] = {
            "predictions": promote(row["baseline"]["predictions"], row["rf"], choice, head)
        }
    counts = result["image_counts"]
    if args.which == "direct":
        _, evaluated = official_matches(rows, args.captures / "annotations.json", "candidate", True)
        for item in counts.values():
            gt = item["baseline"][0] + item["baseline"][2]
            item["candidate"] = [0, 0, gt]
        for image, _, target in evaluated:
            item = counts[str(image)]["candidate"]
            item[0 if target else 1] += 1
            if target:
                item[2] -= 1

    images = {r["id"]: r for r in ann["images"]}
    categories = {r["id"]: r["name"] for r in ann["categories"]}
    mapped = {object_id(x) for x in categories.values()}
    licenses = {r["id"]: r for r in ann["licenses"]}
    credits = json.loads(args.attribution.read_text())
    by_id = {r["image_id"]: r for r in rows}
    delta = {i: f1(counts[str(i)]["candidate"]) - f1(counts[str(i)]["baseline"]) for i in by_id}
    # Best/worst and dense are diagnostics selected from measured examples, not additional tests.
    candidates = [
        (max(delta, key=delta.get), "largest F1 change"),
        (min(delta, key=delta.get), "smallest F1 change"),
        (
            max(by_id, key=lambda i: sum(counts[str(i)]["baseline"][j] for j in (0, 2))),
            "dense case",
        ),
    ]
    candidates.extend((int(i), "verified-source example") for i in credits if int(i) in by_id)
    seen = set()
    manifests = []
    args.out.mkdir(parents=True, exist_ok=True)

    def font(s):
        return ImageFont.truetype(args.font, s)

    for i, why in candidates:
        if i in seen:
            continue
        seen.add(i)
        row = by_id[i]
        width, height = images[i]["width"], images[i]["height"]
        credit = credits.get(str(i))
        image_bytes = (args.captures / f"{i}.image").read_bytes()
        if hashlib.sha256(image_bytes).hexdigest() != row["source_sha256"]:
            raise ValueError("Source bytes changed")
        if credit:
            if images[i]["license"] != 4:
                raise ValueError("Only verified CC BY source images in this export")
            with Image.open(io.BytesIO(image_bytes)) as photo:
                original = photo.convert("RGB")
        else:
            original = Image.new("RGB", (width, height), (32, 40, 54))
        observed = {}
        for k in ("baseline", "candidate"):
            observed[k] = [
                dict(p, label=CATEGORIES.get(p["category"], {}).get("en", p["category"]))
                for p in visible_localized(row[k]["predictions"])
                if p.get("kind") == "object" and p["category"] in mapped
            ]
        observed["reference"] = [
            {
                "label": categories[a["category_id"]] + (" [crowd]" if a["iscrowd"] else ""),
                "box": [
                    a["bbox"][0] / width,
                    a["bbox"][1] / height,
                    (a["bbox"][0] + a["bbox"][2]) / width,
                    (a["bbox"][1] + a["bbox"][3]) / height,
                ],
            }
            for a in ann["annotations"]
            if a["image_id"] == i
        ]
        for item in observed["candidate"]:
            item["added"] = bool(item.get("experimental_rf_corroboration"))
        w, h = 620, 560
        canvas = Image.new("RGB", (w * 3, h + 126), (12, 20, 30))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (10, 5),
            f"{args.which.title()} RF corroboration COCO #{i} — {why} · F1 change {delta[i]:+.3f}",
            font=font(26),
            fill="white",
        )
        draw.text(
            (10, 39),
            "Default visible boxes · actual native detector scores, not calibrated probabilities"
            + (" · source pixels omitted" if not credit else ""),
            font=font(18),
            fill=(180, 194, 209),
        )
        for j, (k, title) in enumerate(
            (
                ("baseline", "Production primary"),
                (
                    "candidate",
                    "Selected learned (no gain)"
                    if args.which == "candidate"
                    else "Direct RF (precision gate failed)",
                ),
                ("reference", "Official COCO reference"),
            )
        ):
            subtitle = (
                "Ground truth incl. crowd"
                if k == "reference"
                else "TP %d · FP %d · FN %d" % tuple(counts[str(i)][k])
            )
            canvas.paste(
                comparison_panel(original, observed[k], title, (w, h), font, subtitle), (j * w, 65)
            )
        footer = (
            f"Photo: {credit['title']} by {credit['creator']} | {credit['source']} | {credit['license']}"
            if credit
            else f"Source metadata: {images[i]['flickr_url']} | {licenses[images[i]['license']]['name']}; source attribution unverified, neutral coordinate diagram only."
        )
        draw.text((10, h + 69), footer, font=font(14), fill=(180, 194, 209))
        draw.text(
            (10, h + 91),
            "Adapted by adding actual detection/reference overlays. Illustrative selection, not another independent test. Production unchanged.",
            font=font(15),
            fill=(180, 194, 209),
        )
        file = args.out / f"rf-{args.which}-{i}.jpg"
        canvas.save(file, quality=92, optimize=True)
        original.close()
        canvas.close()
        manifests.append(
            {
                "image_id": i,
                "reason": why,
                "filename": file.name,
                "source_pixels_shown": bool(credit),
                "source_sha256": row["source_sha256"],
                "source_metadata": images[i]["flickr_url"],
                "verified_credit": credit,
                "counts": counts[str(i)],
            }
        )
    write_json(
        args.out / "illustrations-reference.json",
        {
            "rule": choice,
            "scope": "Actual default-overlay boxes and independent RF promotions with licensed original pixels only when individual source attribution verified; remaining illustrations neutral diagrams",
            "cases": manifests,
        },
    )


if __name__ == "__main__":
    main()
