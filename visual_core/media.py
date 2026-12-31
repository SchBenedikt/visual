"""Local decoding only. No user-supplied paths, URLs or playlist demuxers."""

import csv
import hashlib
import io
import json
import subprocess
import warnings

from PIL import Image, ImageCms, ImageOps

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


def ocr(image, languages):
    out = io.BytesIO()
    image.thumbnail((2400, 2400))
    image.save(out, format="PNG")
    run = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", languages, "tsv"],
        input=out.getvalue(),
        capture_output=True,
        check=True,
        timeout=90,
    )
    words = []
    for row in csv.DictReader(io.StringIO(run.stdout.decode("utf-8")), delimiter="\t"):
        if row.get("level") != "5" or not row.get("text", "").strip():
            continue
        left, t, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
        words.append(
            {
                "text": row["text"],
                "confidence": float(row["conf"]) / 100,
                "box": [
                    left / image.width,
                    t / image.height,
                    (left + w) / image.width,
                    (t + h) / image.height,
                ],
                "line": [int(row[k]) for k in ("block_num", "par_num", "line_num")],
            }
        )
    return {
        "text": " ".join(w["text"] for w in words),
        "words": words,
        "configured_languages": languages,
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
