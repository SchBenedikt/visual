"""Portable recognition export; never label a model score as a calibrated probability."""

import csv
import io
import math

CSV_FIELDS = (
    "media_id",
    "row_type",
    "kind",
    "category",
    "label",
    "timestamp_seconds",
    "raw_model_score",
    "score_type",
    "evidence_level",
    "uncertain",
    "x_min_normalized",
    "y_min_normalized",
    "x_max_normalized",
    "y_max_normalized",
    "model",
    "revision",
    "ocr_text",
    "ocr_raw_confidence",
)


def _safe_cell(value):
    """Treat user/model text as literal text when spreadsheets open the CSV."""
    if value is None:
        return ""
    if isinstance(value, str):
        # Spreadsheet formula injection is possible even behind CSV quotes.
        probe = value.lstrip().lstrip("\ufeff\u200b").lstrip()
        if probe.startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠")) or value.startswith(
            ("\t", "\r", "\n")
        ):
            return "'" + value
        return value
    if isinstance(value, (bool, int, float)):
        return value if not isinstance(value, float) or math.isfinite(value) else ""
    return ""


def _box_fields(box):
    valid = (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(type(v) in (int, float) and math.isfinite(v) for v in box)
        and 0 <= box[0] < box[2] <= 1
        and 0 <= box[1] < box[3] <= 1
    )
    return list(box) if valid else [None] * 4


def _label(row):
    return row.get("label") or row.get("category", "").rsplit(".", 1)[-1].replace("_", " ")


def recognition_csv(media):
    """One row per prediction or OCR word; no fabricated geometry or scores.

    The canonical JSON metadata remains lossless. This export intentionally
    excludes nested masks, alternate proposals, correction details and original
    filenames; these remain available through their structured API routes.
    """
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(CSV_FIELDS)

    def append(row):
        writer.writerow([_safe_cell(v) for v in row])

    media_id = media.get("id")
    for p in media.get("predictions", []):
        append(
            [
                media_id,
                "prediction",
                p.get("kind"),
                p.get("category"),
                _label(p),
                p.get("timestamp"),
                p.get("score"),
                p.get("score_type"),
                p.get("evidence_level"),
                p.get("uncertain"),
                *_box_fields(p.get("box")),
                p.get("model"),
                p.get("revision"),
                None,
                None,
            ]
        )
    # OCR records are per sampled frame. Retain words when present; old
    # aggregate-only records keep their text without inventing word boxes.
    for frame in media.get("ocr") or []:
        if not isinstance(frame, dict):
            continue
        records = frame.get("words")
        if not records:
            records = [{"text": frame.get("text")}]
        for word in records:
            if not isinstance(word, dict) or not word.get("text"):
                continue
            append(
                [
                    media_id,
                    "ocr",
                    None,
                    None,
                    None,
                    frame.get("timestamp"),
                    None,
                    word.get("confidence_type"),
                    word.get("evidence"),
                    None,
                    *_box_fields(word.get("box")),
                    None,
                    None,
                    word["text"],
                    word.get("confidence"),
                ]
            )
    return output.getvalue().encode("utf-8")
