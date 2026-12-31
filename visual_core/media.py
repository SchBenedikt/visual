"""Local decoding only. No user-supplied paths, URLs or playlist demuxers."""

import csv
import hashlib
import io
import json
import math
import os
import subprocess
import time
import unicodedata
import warnings

from PIL import Image, ImageCms, ImageOps

from .tiling import tile_grid

VIDEO_FORMATS = {
    ".mp4": "mov",
    ".mov": "mov",
    ".mkv": "matroska",
    ".webm": "matroska",
    ".avi": "avi",
}


def image_rgb(data, max_pixels):
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as img:
            if img.width * img.height > max_pixels:
                raise ValueError("Pixel limit exceeded")
            img = ImageOps.exif_transpose(img)
            if img.info.get("icc_profile"):
                try:
                    img = ImageCms.profileToProfile(
                        img,
                        io.BytesIO(img.info["icc_profile"]),
                        ImageCms.createProfile("sRGB"),
                        outputMode="RGB",
                    )
                except (OSError, ValueError, ImageCms.PyCMSError):
                    pass
            if "A" in img.getbands():
                rgba = img.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, "white")
                bg.alpha_composite(rgba)
                img = bg
            return img.convert("RGB")


def frames(path, suffix, settings, frame_count, on_plan=None):
    fmt = VIDEO_FORMATS.get(suffix)
    if not fmt:
        if on_plan:
            on_plan(1)
        yield None, image_rgb(path.read_bytes(), settings.max_pixels)
        return
    base = ["-protocol_whitelist", "file,pipe", "-f", fmt]
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            *base,
            "-show_entries",
            "format=duration:stream=codec_type,width,height",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    info = json.loads(probe.stdout)
    duration = float(info["format"]["duration"])
    videos = [s for s in info["streams"] if s["codec_type"] == "video"]
    if not videos or duration <= 0 or duration > settings.video_seconds:
        raise ValueError("Unsupported video duration")
    if any(s["width"] * s["height"] > settings.max_pixels for s in videos):
        raise ValueError("Video pixel limit exceeded")
    count = min(settings.max_frames, frame_count, max(1, int(duration / 3) + 1))
    if on_plan:
        on_plan(count)
    seen = set()
    for i in range(count):
        timestamp = (i + 0.5) * duration / count
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-threads",
            "1",
            *base,
            "-ss",
            str(timestamp),
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-vf",
            "scale=1024:1024:force_original_aspect_ratio=decrease",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-threads",
            "1",
            "pipe:1",
        ]
        out = subprocess.run(cmd, check=True, capture_output=True, timeout=45).stdout
        if not out:
            continue
        img = image_rgb(out, settings.max_pixels)
        fingerprint = hashlib.sha256(img.resize((32, 32)).tobytes()).digest()
        if fingerprint not in seen:
            seen.add(fingerprint)
            yield round(timestamp, 3), img
    if not seen:
        raise ValueError("No decodable video frames")


OCR_MAX_SIDE = 2400
OCR_DETAIL_SIZE = 2000
OCR_DETAIL_BUDGET = 16
OCR_TIME_BUDGET = 90.0
OCR_MAX_WORDS = 10000
OCR_VERIFY_BUDGET = 64
OCR_HYPOTHESIS_LIMIT = 512


def _ocr_pass(image, languages, *, timeout, sparse=False, psm=None):
    """Run the local executable on bounded image bytes, not a user path."""
    out = io.BytesIO()
    image = image.copy()
    image.thumbnail((OCR_MAX_SIDE, OCR_MAX_SIDE))
    image.save(out, format="PNG")
    command = ["tesseract", "stdin", "stdout", "-l", languages]
    if sparse or psm is not None:
        command += ["--psm", str(11 if sparse else psm)]
    command += ["tsv"]
    run = subprocess.run(
        command,
        input=out.getvalue(),
        capture_output=True,
        check=True,
        timeout=timeout,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    words = []
    for row in csv.DictReader(io.StringIO(run.stdout.decode("utf-8")), delimiter="\t"):
        if row.get("level") != "5" or not row.get("text", "").strip():
            continue
        try:
            left, top, width, height = (int(row[k]) for k in ("left", "top", "width", "height"))
            confidence = float(row["conf"]) / 100
            line = [int(row[k]) for k in ("block_num", "par_num", "line_num")]
        except (ValueError, KeyError, TypeError):
            continue
        if width <= 0 or height <= 0 or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            continue
        box = [
            max(0.0, left / image.width),
            max(0.0, top / image.height),
            min(1.0, (left + width) / image.width),
            min(1.0, (top + height) / image.height),
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        words.append(
            {
                "text": row["text"],
                "confidence": confidence,
                "confidence_type": "raw_tesseract_score",
                "box": box,
                "line": line,
            }
        )
    return words


def _word_key(text):
    return unicodedata.normalize("NFKC", text).strip().casefold()


def _word_token(text):
    return "".join(c for c in _word_key(text) if c.isalnum())


def _word_overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return (
        intersection / max(area_a + area_b - intersection, 1e-12),
        intersection / max(min(area_a, area_b), 1e-12),
        min(area_a, area_b) / max(area_a, area_b, 1e-12),
    )


def _word_cells(box):
    """Small normalized spatial index; avoid comparing every word to every other word."""
    scale = 32
    bounds = [min(scale - 1, max(0, int(v * scale))) for v in box]
    return {
        (x, y)
        for x in range(bounds[0], bounds[2] + 1)
        for y in range(bounds[1], bounds[3] + 1)
    }


def _merge_ocr_words(global_words, detail_words):
    rows = []
    cells = {}

    def index(n, row):
        for cell in _word_cells(row["box"]):
            cells.setdefault(cell, set()).add(n)

    def unindex(n, row):
        for cell in _word_cells(row["box"]):
            cells[cell].discard(n)

    truncated = False
    for row in [*global_words, *detail_words]:
        candidates = set()
        for cell in _word_cells(row["box"]):
            candidates.update(cells.get(cell, ()))
        duplicates = []
        for n in candidates:
            prior = rows[n]
            iou, containment, scale = _word_overlap(prior["box"], row["box"])
            same = _word_key(prior["text"]) == _word_key(row["text"])
            # Same text at another position is a separate occurrence. At almost
            # identical geometry, conflicting readings are alternative hypotheses,
            # not two physical words. Do not merge a multi-word box with one word.
            if (same and (iou >= 0.45 or (containment >= 0.9 and scale >= 0.5))) or iou >= 0.75:
                duplicates.append((iou, n))
        if duplicates:
            n = max(duplicates)[1]
            prior = rows[n]
            if row["confidence"] > prior["confidence"]:
                unindex(n, prior)
                replacement = dict(row)
                if prior.get("source") == "global":
                    replacement["line"] = prior["line"]
                rows[n] = replacement
                index(n, replacement)
        else:
            if len(rows) >= OCR_MAX_WORDS:
                truncated = True
                continue
            index(len(rows), row)
            rows.append(row)
    return rows, truncated


def _detail_ocr_words(image, tile, languages, pass_id, timeout):
    crop = image.crop(tile.bounds())
    words = _ocr_pass(crop, languages, timeout=timeout, sparse=True)
    width, height = image.size
    cw, ch = crop.size
    output = []
    for word in words:
        x1, y1, x2, y2 = word["box"]
        # A clipped word should be recovered by the overlapping neighboring
        # tile; don't insert an artificial fragment at an internal seam.
        if (
            (x1 * cw <= 2 and tile.left > 0)
            or (y1 * ch <= 2 and tile.top > 0)
            or ((1 - x2) * cw <= 2 and tile.right < width)
            or ((1 - y2) * ch <= 2 and tile.bottom < height)
        ):
            continue
        if word["confidence"] < 0.5:
            continue
        block, par, line = word["line"]
        output.append(
            dict(
                word,
                box=[
                    (tile.left + x1 * cw) / width,
                    (tile.top + y1 * ch) / height,
                    (tile.left + x2 * cw) / width,
                    (tile.top + y2 * ch) / height,
                ],
                line=[pass_id * 1000000 + block, par, line],
                source="detail",
                source_pass=pass_id,
            )
        )
    return output


def _word_context(image, box, *, line):
    """Return original-pixel context and its coordinates, including surrounding text."""
    width, height = image.size
    x1, y1, x2, y2 = (box[0] * width, box[1] * height, box[2] * width, box[3] * height)
    wh = max(1.0, y2 - y1)
    padx = max(3.0, 2.5 * wh if line else 0.15 * wh)
    pady = max(3.0, 0.45 * wh if line else 0.15 * wh)
    rect = (
        max(0, math.floor(x1 - padx)),
        max(0, math.floor(y1 - pady)),
        min(width, math.ceil(x2 + padx)),
        min(height, math.ceil(y2 + pady)),
    )
    crop = image.crop(rect)
    scale = min(4.0, max(1.0, 42.0 / wh))
    if scale > 1:
        crop = crop.resize(
            (round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS
        )
    return crop, rect


def _local_reading_agreement(image, languages, word, deadline):
    """Re-read the original region in both line and isolated-word segmentation.

    Agreement between readings is evidence, not independent model confirmation
    or a calibrated likelihood.
    """
    token = _word_token(word["text"])
    crop, rect = _word_context(image, word["box"], line=True)
    width, height = image.size
    left, top, right, bottom = rect
    remaining = deadline - time.monotonic()
    if remaining <= 1:
        return False
    context_words = _ocr_pass(crop, languages, timeout=min(remaining, 6), psm=7)
    matched = False
    for candidate in context_words:
        x1, y1, x2, y2 = candidate["box"]
        mapped = [
            (left + x1 * (right - left)) / width,
            (top + y1 * (bottom - top)) / height,
            (left + x2 * (right - left)) / width,
            (top + y2 * (bottom - top)) / height,
        ]
        iou, containment, scale = _word_overlap(mapped, word["box"])
        if (
            candidate["confidence"] >= 0.6
            and _word_token(candidate["text"]) == token
            and (iou >= 0.4 or (containment >= 0.8 and scale >= 0.5))
        ):
            matched = True
            break
    if not matched:
        return False
    remaining = deadline - time.monotonic()
    if remaining <= 1:
        return False
    crop, _ = _word_context(image, word["box"], line=False)
    tight = _ocr_pass(crop, languages, timeout=min(remaining, 6), psm=8)
    return bool(tight) and min(w["confidence"] for w in tight) >= 0.6 and (
        "".join(_word_token(w["text"]) for w in tight) == token
    )


def _verify_ocr_candidates(image, languages, rows, deadline):
    """Bounded, automated evidence checks; unconfirmed detail stays out of searchable text."""
    eligible = [
        row for row in rows if len(_word_token(row["text"])) >= 2 and row["confidence"] >= 0.5
    ]
    # Group literal readings first, avoiding quadratic comparisons across all
    # distinct text in a busy photograph.
    by_token_cell = {}
    for n, row in enumerate(eligible):
        token = _word_token(row["text"])
        for cell in _word_cells(row["box"]):
            by_token_cell.setdefault((token, cell), set()).add(n)
    confirmed = []
    accepted_cells = {}
    hypotheses = []
    checked = 0

    def accept(row, token, evidence):
        n = len(confirmed)
        confirmed.append(dict(row, evidence=evidence))
        for cell in _word_cells(row["box"]):
            accepted_cells.setdefault((token, cell), set()).add(n)

    for row in sorted(eligible, key=lambda x: x["confidence"], reverse=True):
        token = _word_token(row["text"])
        cells = _word_cells(row["box"])
        accepted_near = set()
        possible_agreement = set()
        for cell in cells:
            accepted_near.update(accepted_cells.get((token, cell), ()))
            possible_agreement.update(by_token_cell.get((token, cell), ()))
        if any(
            _word_overlap(confirmed[n]["box"], row["box"])[0] >= 0.45
            for n in accepted_near
        ):
            continue
        agreement = any(
            eligible[n].get("source_pass") != row.get("source_pass")
            and _word_overlap(eligible[n]["box"], row["box"])[0] >= 0.4
            for n in possible_agreement
        )
        if agreement:
            accept(row, token, "cross_scale_reading_agreement")
            continue
        if checked < OCR_VERIFY_BUDGET and deadline - time.monotonic() > 1:
            checked += 1
            try:
                if _local_reading_agreement(image, languages, row, deadline):
                    accept(row, token, "localized_reading_agreement")
                    continue
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                pass
        if len(hypotheses) < OCR_HYPOTHESIS_LIMIT:
            hypotheses.append(dict(row, evidence="unconfirmed_detail"))
    return confirmed, hypotheses, checked


def ocr(image, languages):
    """Global OCR plus bounded, overlapping high-resolution detail for large images."""
    start = time.monotonic()
    deadline = start + OCR_TIME_BUDGET
    global_words = [
        dict(word, source="global", evidence="single_global_reading")
        for word in _ocr_pass(image, languages, timeout=OCR_TIME_BUDGET)
    ]
    tiles = (
        tile_grid(*image.size, OCR_DETAIL_SIZE, 0.2, OCR_DETAIL_BUDGET)
        if max(image.size) > OCR_MAX_SIDE
        else []
    )
    detail_words = []
    completed = 0
    sparse_completed = False
    detail_word_limit = False
    if tiles and deadline - time.monotonic() > 1:
        try:
            sparse = _ocr_pass(image, languages, timeout=deadline - time.monotonic(), sparse=True)
            detail_words.extend(
                dict(
                    word, source="global_sparse", source_pass=0,
                    line=[word["line"][0] + 900000, *word["line"][1:]],
                )
                for word in sparse
            )
            if len(detail_words) > OCR_MAX_WORDS:
                del detail_words[OCR_MAX_WORDS:]
                detail_word_limit = True
            sparse_completed = True
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            pass
    for pass_id, tile in enumerate(tiles, 1):
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            break
        try:
            new_words = _detail_ocr_words(image, tile, languages, pass_id, remaining)
            available = OCR_MAX_WORDS - len(detail_words)
            if len(new_words) > available:
                detail_word_limit = True
            detail_words.extend(new_words[:available])
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            # Preserve the successful global pass and identify incomplete coverage.
            break
        completed += 1
        if detail_word_limit:
            break
    # Same-model multi-scale/readback corroboration reduces accidental texture
    # readings. It is not a guarantee of correct transcription.
    verified, hypotheses, checked = _verify_ocr_candidates(image, languages, detail_words, deadline)
    words, truncated = _merge_ocr_words(global_words, verified)
    if tiles:
        # Keep each OCR line together; global and detail block IDs are disjoint.
        line_positions = {}
        for word in words:
            key = tuple(word["line"])
            y, x = word["box"][1], word["box"][0]
            prior = line_positions.get(key, (y, x))
            line_positions[key] = (min(prior[0], y), min(prior[1], x))
        words.sort(key=lambda word: (line_positions[tuple(word["line"])], word["box"][0]))
    return {
        "text": " ".join(w["text"] for w in words),
        "words": words,
        "configured_languages": languages,
        "hypotheses": hypotheses,
        "analysis": {
            "mode": "global_and_overlapping_detail" if tiles else "global",
            "detail_passes_planned": len(tiles),
            "detail_passes_completed": completed,
            "detail_complete": completed == len(tiles) and not detail_word_limit,
            "global_sparse_completed": sparse_completed,
            "raw_detail_words": len(detail_words),
            "corroborated_detail_words": len(verified),
            "local_readbacks_attempted": checked,
            "verification_budget_reached": checked >= OCR_VERIFY_BUDGET,
            "hypothesis_limit_reached": len(hypotheses) >= OCR_HYPOTHESIS_LIMIT,
            "detail_word_limit_reached": detail_word_limit,
            "word_limit_reached": truncated,
            "raw_scores_calibrated": False,
        },
    }


def thumbnail_jpeg(image):
    """Bounded EXIF-free preview, never retain a full original."""
    img = image.copy()
    img.thumbnail((960, 960))
    for quality in (82, 65, 45, 28):
        buffer = io.BytesIO()
        img.save(buffer, "JPEG", quality=quality, optimize=True)
        if buffer.tell() <= 256 * 1024:
            return buffer.getvalue()
    img.thumbnail((480, 480))
    buffer = io.BytesIO()
    img.save(buffer, "JPEG", quality=50)
    return buffer.getvalue() if buffer.tell() <= 256 * 1024 else None
