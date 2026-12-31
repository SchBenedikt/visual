"""Draw normalized boxes. Private bytes travel inline, not via a public static media route."""

import base64
import hashlib
import html
import io
import json

from PIL import Image, ImageDraw


def inline_image(data, alt="Preview"):
    return (
        '<img style="width:100%;height:auto;border-radius:12px" alt="'
        + html.escape(alt, quote=True)
        + '" src="data:image/jpeg;base64,'
        + base64.b64encode(data).decode("ascii")
        + '"/>'
    )


def inline_json(data, name="visual-result.json"):
    encoded = base64.b64encode(json.dumps(data, ensure_ascii=False, indent=2).encode()).decode(
        "ascii"
    )
    return (
        '<a download="'
        + html.escape(name, quote=True)
        + '" href="data:application/json;base64,'
        + encoded
        + '">Download JSON</a>'
    )


def color_for(category):
    digest = hashlib.sha256(category.encode()).digest()
    return tuple(90 + x % 166 for x in digest[:3])


def boxes_on_preview(data, predictions, *, show_boxes=True, show_labels=True, tiles=()):
    image = Image.open(io.BytesIO(data)).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for tile in tiles:
        draw.rectangle(
            (tile[0] * w, tile[1] * h, tile[2] * w, tile[3] * h), outline="#ffffff", width=1
        )
    if show_boxes:
        for p in predictions:
            if not p.get("box"):
                continue
            category = p.get("label") or p["category"].split(".")[-1].replace("_", " ")
            color = color_for(p["category"])
            x1, y1, x2, y2 = p["box"][0] * w, p["box"][1] * h, p["box"][2] * w, p["box"][3] * h
            draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, w // 400))
            if show_labels:
                label = f"{category} {p['score']:.2f}" + (" ?" if p.get("uncertain") else "")
                left, top, right, bottom = draw.textbbox((0, 0), label)
                y = max(0, y1 - (bottom - top) - 7)
                draw.rectangle(
                    (x1, y, min(w, x1 + right - left + 6), y + bottom - top + 6), fill=color
                )
                draw.text((x1 + 3, y + 1), label, fill="#0b1014")
    out = io.BytesIO()
    image.save(out, "JPEG", quality=88)
    return out.getvalue()


def crop_preview(data, box):
    image = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = image.size
    image = image.crop(
        (
            max(0, int(box[0] * w)),
            max(0, int(box[1] * h)),
            min(w, max(1, int(box[2] * w + 0.999))),
            min(h, max(1, int(box[3] * h + 0.999))),
        )
    )
    image.thumbnail((600, 600))
    if min(image.size) > 0 and max(image.size) < 300:
        image = image.resize((image.width * 2, image.height * 2))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85)
    return out.getvalue()
