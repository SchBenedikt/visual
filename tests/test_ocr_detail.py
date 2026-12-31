import hashlib
import json
import shutil
import subprocess
import time
from dataclasses import asdict

import pytest
from PIL import Image, ImageDraw, ImageFont

from visual_core import media
from visual_core.engine import MODELS, VERSION, Options
from visual_core.tiling import Tile


def word(text, box, confidence=0.8, source="global"):
    return {
        "text": text,
        "box": box,
        "confidence": confidence,
        "confidence_type": "raw_tesseract_score",
        "source": source,
        "line": [1, 1, 1],
    }


def test_spatial_ocr_dedup_preserves_distinct_repeated_words():
    first = word("MARKET", [0.1, 0.1, 0.2, 0.15], 0.65)
    repeated = word("MARKET", [0.6, 0.1, 0.7, 0.15])
    overlap = word("Market", [0.101, 0.1, 0.201, 0.15], 0.94, "detail")
    conflict = word("M ARKET", [0.102, 0.1, 0.201, 0.15], 0.55, "detail")
    nearby = word("SHOP", [0.205, 0.1, 0.25, 0.15], 0.9, "detail")
    result, truncated = media._merge_ocr_words([first, repeated], [overlap, conflict, nearby])
    assert not truncated
    assert [w["text"] for w in result] == ["Market", "MARKET", "SHOP"]
    assert result[0]["confidence"] == 0.94
    assert result[0]["line"] == first["line"]


def test_detail_word_boxes_map_to_original_and_seam_fragments_are_excluded(monkeypatch):
    def fake_pass(image, languages, *, timeout, sparse=False):
        assert sparse
        assert image.size == (1000, 1000)
        return [
            word("FULL", [0.2, 0.3, 0.4, 0.4], 0.9),
            word("FRAGMENT", [0.0, 0.2, 0.1, 0.3], 0.99),
            word("NOISE", [0.5, 0.4, 0.6, 0.5], 0.3),
        ]

    monkeypatch.setattr(media, "_ocr_pass", fake_pass)
    result = media._detail_ocr_words(
        Image.new("RGB", (2000, 1000)), Tile(500, 0, 1500, 1000), "eng", 2, 3.0
    )
    assert len(result) == 1
    assert result[0]["text"] == "FULL"
    assert result[0]["box"] == pytest.approx([0.35, 0.3, 0.45, 0.4])
    assert result[0]["line"] == [2000001, 1, 1]


def test_partial_detail_is_reported_without_losing_global_result(monkeypatch):
    def fake_pass(image, languages, *, timeout, sparse=False):
        if sparse:
            raise subprocess.TimeoutExpired("tesseract", timeout)
        return [word("GLOBAL", [0.2, 0.2, 0.4, 0.3])]

    monkeypatch.setattr(media, "_ocr_pass", fake_pass)
    image = Image.new("RGB", (3000, 1000))
    result = media.ocr(image, "eng")
    assert image.size == (3000, 1000)
    assert result["text"] == "GLOBAL"
    assert result["analysis"]["detail_passes_planned"] > 0
    assert result["analysis"]["detail_passes_completed"] == 0
    assert not result["analysis"]["detail_complete"]
    assert result["analysis"]["raw_scores_calibrated"] is False


def test_ocr_word_budget_is_explicit(monkeypatch):
    monkeypatch.setattr(media, "OCR_MAX_WORDS", 1)
    a = word("A", [0.1, 0.1, 0.2, 0.2])
    b = word("B", [0.5, 0.5, 0.6, 0.6])
    rows, truncated = media._merge_ocr_words([a], [b])
    assert rows == [a]
    assert truncated


def test_ocr_changes_cache_identity_without_invalidating_non_ocr_entries():
    def previous(options):
        value = {"options": asdict(options), "taxonomy": VERSION, "models": MODELS, "pipeline": 8}
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    plain = Options()
    enabled = Options(ocr=True)
    assert plain.pipeline() == previous(plain)
    assert enabled.pipeline() != previous(enabled)


def test_detail_requires_spatial_agreement_or_local_readback(monkeypatch):
    a = dict(word("MARKET", [0.1, 0.1, 0.2, 0.2], 0.9), source_pass=1)
    b = dict(word("market", [0.101, 0.1, 0.201, 0.2], 0.8), source_pass=2)
    c = dict(word("MARKET", [0.6, 0.6, 0.7, 0.7], 0.95), source_pass=1)
    d = dict(word("NOISE", [0.4, 0.4, 0.5, 0.5], 0.97), source_pass=1)
    e = dict(word("SHOP", [0.7, 0.1, 0.8, 0.2], 0.85), source_pass=1)
    monkeypatch.setattr(
        media, "_local_reading_agreement", lambda image, languages, row, deadline: row is e
    )
    confirmed, hypotheses, checked = media._verify_ocr_candidates(
        Image.new("RGB", (10, 10)), "eng", [a, b, c, d, e], time.monotonic() + 10
    )
    assert [w["text"] for w in confirmed] == ["MARKET", "SHOP"]
    assert [w["evidence"] for w in confirmed] == [
        "cross_scale_reading_agreement",
        "localized_reading_agreement",
    ]
    assert {w["text"] for w in hypotheses} == {"MARKET", "NOISE"}
    assert checked == 3


def test_actual_large_image_ocr_retains_small_spatial_text():
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract not installed")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        pytest.skip("Test font unavailable")
    image = Image.new("RGB", (4200, 2600), "white")
    draw = ImageDraw.Draw(image)
    draw.text((120, 110), "FLOWERS", font=font, fill="black")
    draw.text((3400, 2070), "BICYCLES", font=font, fill="black")
    result = media.ocr(image, "eng")
    assert result["analysis"]["detail_complete"]
    for label, x, y in (("FLOWERS", 120, 110), ("BICYCLES", 3400, 2070)):
        candidates = [w for w in result["words"] if label in w["text"].upper()]
        assert len(candidates) == 1
        box = candidates[0]["box"]
        assert box[0] == pytest.approx(x / image.width, abs=0.02)
        assert box[1] == pytest.approx(y / image.height, abs=0.02)
        assert candidates[0]["confidence_type"] == "raw_tesseract_score"
