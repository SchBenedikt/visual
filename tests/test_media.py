import shutil
import subprocess

import pytest
from PIL import Image, ImageDraw, ImageFont

from visual_core.config import Settings
from visual_core.media import frames, ocr


def test_local_video_decoding(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg not installed")
    p = tmp_path / "video.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=320x240:rate=8",
            "-t",
            "6",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            str(p),
        ],
        check=True,
        timeout=30,
    )
    s = Settings(data=tmp_path, tokens={"test": "x" * 32}, max_frames=2)
    result = list(frames(p, ".mp4", s, 2))
    assert 1 <= len(result) <= 2
    assert all(t > 0 and img.mode == "RGB" for t, img in result)


def test_real_ocr():
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract not installed")
    img = Image.new("RGB", (800, 170), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 64)
    except OSError:
        pytest.skip("Test font unavailable")
    draw.text((20, 30), "VISUAL 2026", font=font, fill="black")
    data = ocr(img, "eng")
    assert "VISUAL" in data["text"] and "2026" in data["text"]
    assert all(0 <= v <= 1 for w in data["words"] for v in w["box"])
