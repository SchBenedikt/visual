"""Draw normalized boxes. Private bytes travel inline, not via a public static media route."""

import base64
import hashlib
import html
import io
import json
import math

from PIL import Image, ImageDraw

MAX_INLINE_EXPORT_BYTES = 2 * 1024**2


def inline_image(data, alt="Preview"):
    return (
        '<img style="width:100%;height:auto;border-radius:12px" alt="'
        + html.escape(alt, quote=True)
        + '" src="data:image/jpeg;base64,'
        + base64.b64encode(data).decode("ascii")
        + '"/>'
    )


def inline_download(data, name, mime_type, label):
    """Private, inline downloads; avoid a public Streamlit media file URL."""
    if mime_type not in {"application/json", "text/csv", "image/jpeg"}:
        raise ValueError("Unsupported export format")
    if len(data) > MAX_INLINE_EXPORT_BYTES:
        raise ValueError("Export exceeds inline download size")
    encoded = base64.b64encode(data).decode("ascii")
    return (
        '<a download="'
        + html.escape(name, quote=True)
        + '" href="data:'
        + mime_type
        + ";base64,"
        + encoded
        + '">'
        + html.escape(label)
        + "</a>"
    )


def inline_json(data, name="visual-result.json"):
    return inline_download(
        json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
        name,
        "application/json",
        "Download JSON",
    )


def inline_zoom_image(data, alt="Preview", zoom=100):
    """Scrollable magnification of the retained image, with no new inferred detail."""
    if zoom not in (100, 150, 200, 300):
        raise ValueError("Unsupported zoom")
    return (
        '<div style="width:100%;max-height:70vh;overflow:auto;border-radius:12px;'
        'background:#141a23" aria-label="Scrollable preview">'
        '<img style="display:block;width:'
        + str(zoom)
        + '%;height:auto;max-width:none" alt="'
        + html.escape(alt, quote=True)
        + '" src="data:image/jpeg;base64,'
        + base64.b64encode(data).decode("ascii")
        + '"/></div>'
    )


def color_for(category):
    digest = hashlib.sha256(category.encode()).digest()
    return tuple(90 + x % 166 for x in digest[:3])


def decode_preview(value):
    """Bounded, validated base64 JPEG delivered in the private gallery response."""
    if not value:
        return None
    if not isinstance(value, str) or len(value) > 350_000:
        raise ValueError("Invalid preview size")
    data = base64.b64decode(value, validate=True)
    if len(data) > 256 * 1024:
        raise ValueError("Invalid preview size")
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "JPEG" or max(im.size) > 960:
            raise ValueError("Invalid retained preview")
        im.verify()
    return data


def raw_score_label(p):
    """Keep distinct model score scales explicit; never present a probability."""
    labels = {
        "open_vocabulary_raw_score": "Grounding DINO raw",
        "owlv2_raw_score": "OWLv2 class raw",
        "detector_score": "RT-DETR raw",
        "raw_sigmoid": "SigLIP raw",
        "relative_taxonomy_softmax": "Relative scene ranking",
    }
    score = p.get("score")
    if not isinstance(score, (int, float)) or not math.isfinite(score):
        return "Score unavailable"
    label = f"{labels.get(p.get('score_type'), 'Raw model score')} {score:.2f}"
    objectness = p.get("objectness_raw")
    if isinstance(objectness, (int, float)) and math.isfinite(objectness):
        label += f" · raw objectness {objectness:.2f}"
    return label


def supported_or_legacy(p):
    """Legacy localized rows remain visible but are not newly assessed."""
    return p.get("evidence_level") in (None, "cross_detector", "crop_supported")


def strong_model_only(p):
    """Existing primary-detector high raw-score convention, not calibrated evidence."""
    score = p.get("score")
    crop = p.get("crop_evidence") or {}
    margin = crop.get("raw_similarity_margin") if isinstance(crop, dict) else None
    return (
        p.get("evidence_level") in ("candidate", "not_assessed")
        and not (isinstance(margin, (int, float)) and math.isfinite(margin) and margin <= -0.08)
        and p.get("score_type") == "detector_score"
        and isinstance(score, (int, float))
        and math.isfinite(score)
        and score >= 0.75
        and not p.get("competing_labels")
        and not p.get("edge_truncated")
    )


def default_visible(p):
    """Show supported and plausible primary-only detections without conflating evidence."""
    return supported_or_legacy(p) or strong_model_only(p)


def visible_localized(rows, show_all=False):
    """Identical default evidence policy for detail, category, live and object views."""
    return [
        p for p in rows if valid_normalized_box(p.get("box")) and (show_all or default_visible(p))
    ]


def provisional_box(p):
    return not supported_or_legacy(p) or p.get("uncertain") or p.get("competing_labels")


def evidence_label(p):
    if not p.get("box"):
        return "Image-level hypothesis (not localized)"
    sources = set(p.get("sources") or [p.get("source", "global")])
    closed = bool(sources & {"global", "tile"})
    open_vocab = bool(sources & {"open_vocabulary", "open_vocabulary_tile"})
    if closed and open_vocab:
        support = "Two detector families localized the same category"
    elif len(sources) > 1:
        support = "Consistent across source passes"
    else:
        support = "Single-source candidate"
    level = p.get("evidence_level")
    if level is not None:
        support = {
            "cross_detector": "Supported: cross-detector localization",
            "crop_supported": "Supported: crop-level semantic evidence",
            "candidate": "Provisional: single/ambiguous candidate",
            "contradicted": "Contradicted by crop-level evidence",
            "not_assessed": "Not assessed by additional evidence",
        }.get(level, "Unknown evidence state")
    else:
        support = "Legacy evidence (not newly assessed); " + support
    if strong_model_only(p):
        support = "Strong primary-model score only; not independently corroborated"
    crop = p.get("crop_evidence")
    if isinstance(crop, dict):
        margin = crop.get("raw_similarity_margin")
        if isinstance(margin, (int, float)) and math.isfinite(margin):
            support += f"; raw crop margin {margin:.3f}"
        alternative = crop.get("top_alternative")
        if isinstance(alternative, str):
            support += "; alternative: " + alternative.rsplit(".", 1)[-1].replace("_", " ")
    if p.get("edge_truncated"):
        support += "; crop edge"
    if p.get("competing_labels"):
        alternatives = ", ".join(
            x["category"].rsplit(".", 1)[-1].replace("_", " ") for x in p["competing_labels"]
        )
        support += "; competing labels: " + alternatives
    if provisional_box(p):
        support += "; review suggested"
    return support


def _dashed_rectangle(draw, box, color, width):
    x1, y1, x2, y2 = box
    step = max(6, width * 4)
    for x in range(int(x1), int(x2), step):
        draw.line((x, y1, min(x + step * 0.6, x2), y1), fill=color, width=width)
        draw.line((x, y2, min(x + step * 0.6, x2), y2), fill=color, width=width)
    for y in range(int(y1), int(y2), step):
        draw.line((x1, y, x1, min(y + step * 0.6, y2)), fill=color, width=width)
        draw.line((x2, y, x2, min(y + step * 0.6, y2)), fill=color, width=width)


def boxes_on_preview(
    data, predictions, *, show_boxes=True, show_labels=True, tiles=(), highlight_category=None
):
    image = Image.open(io.BytesIO(data)).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for tile in tiles:
        draw.rectangle(
            (tile[0] * w, tile[1] * h, tile[2] * w, tile[3] * h), outline="#ffffff", width=1
        )
    if show_boxes:
        for p in predictions:
            if not valid_normalized_box(p.get("box")) or (
                highlight_category is not None and p.get("category") != highlight_category
            ):
                continue
            category = p.get("label") or p["category"].split(".")[-1].replace("_", " ")
            color = "#ffc247" if highlight_category else color_for(p["category"])
            x1, y1, x2, y2 = p["box"][0] * w, p["box"][1] * h, p["box"][2] * w, p["box"][3] * h
            width = max(3, w // 220) if highlight_category else max(2, w // 400)
            if highlight_category:
                draw.rectangle((x1, y1, x2, y2), outline="#1b1b1b", width=width + 2)
            if provisional_box(p):
                _dashed_rectangle(draw, (x1, y1, x2, y2), color, width)
            else:
                draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
            if show_labels:
                score = p.get("score")
                score_text = (
                    f" raw {score:.2f}"
                    if type(score) in (int, float) and math.isfinite(score)
                    else " score unavailable"
                )
                label = category + score_text + (" ?" if provisional_box(p) else "")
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


def valid_normalized_box(box):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in box
        )
        and 0 <= box[0] < box[2] <= 1
        and 0 <= box[1] < box[3] <= 1
    )


def mask_on_preview(data, mask):
    """Decode bounded row-major binary RLE and overlay exact preview pixels.

    Counts alternate background and foreground, starting with background.
    No resizing, arbitrary polygon drawing, or inferred contours are permitted.
    """
    width, height = mask.get("width"), mask.get("height")
    if (
        type(width) is not int
        or type(height) is not int
        or not 1 <= width <= 960
        or not 1 <= height <= 960
    ):
        raise ValueError("Invalid mask dimensions")
    with Image.open(io.BytesIO(data)) as original:
        if original.format != "JPEG" or original.size != (width, height):
            raise ValueError("Mask dimensions do not match preview")
        image = original.convert("RGB")
    counts = mask.get("counts")
    total = width * height
    if not isinstance(counts, list) or not 1 <= len(counts) <= total + 1:
        raise ValueError("Invalid mask runs")
    if any(type(n) is not int or not 0 <= n <= total for n in counts):
        raise ValueError("Invalid mask runs")
    if sum(counts) != total or any(n == 0 for n in counts[1:]) or not sum(counts[1::2]):
        raise ValueError("Invalid mask coverage")
    pixels = b"".join(bytes([118 if i % 2 else 0]) * n for i, n in enumerate(counts))
    opacity = Image.frombytes("L", (width, height), pixels)
    result = Image.composite(Image.new("RGB", (width, height), (32, 215, 164)), image, opacity)
    output = io.BytesIO()
    result.save(output, "JPEG", quality=92)
    return output.getvalue()


def diagnostic_proposals(detail):
    """Only actual bounded, valid localized alternate proposals may be overlaid."""
    rows = detail.get("alternate_proposals", [])
    if not isinstance(rows, list):
        return []
    return [
        dict(row, uncertain=True)
        for row in rows[:256]
        if isinstance(row, dict)
        and isinstance(row.get("category"), str)
        and row["category"] != "object.other.person"
        and valid_normalized_box(row.get("box"))
        and isinstance(row.get("score"), (int, float))
        and math.isfinite(row["score"])
    ]
