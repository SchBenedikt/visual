import pytest
from PIL import Image

from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.tiling import Tile, fuse, remap, tile_grid


@pytest.mark.parametrize("size", [(640, 480), (1536, 1024), (300, 5000), (5000, 300)])
@pytest.mark.parametrize("budget", [2, 4, 9, 16])
def test_bounded_full_coverage(size, budget):
    w, h = size
    grid = tile_grid(w, h, 320, 0.2, budget)
    assert len(grid) <= budget
    if not grid:
        return
    assert min(t.left for t in grid) == 0 and min(t.top for t in grid) == 0
    assert max(t.right for t in grid) == w and max(t.bottom for t in grid) == h
    assert all(0 <= t.left < t.right <= w and 0 <= t.top < t.bottom <= h for t in grid)
    for x in range(0, w, max(1, w // 31)):
        for y in range(0, h, max(1, h // 31)):
            assert any(t.left <= x < t.right and t.top <= y < t.bottom for t in grid)


def test_remap_and_fusion_preserves_other_labels():
    r = {
        "box": [0, 0.1, 0.5, 0.5],
        "category": "object.animal.dog",
        "score": 0.9,
        "uncertain": False,
    }
    cropped = remap(r, Tile(100, 0, 300, 200), 400, 400)
    assert cropped["box"] == [0.25, 0.05, 0.5, 0.25]
    assert cropped["edge_truncated"] and cropped["uncertain"]
    complete = dict(cropped, source="global", edge_truncated=False, uncertain=False, score=0.7)
    bird = dict(complete, category="object.animal.bird")
    result = fuse([cropped, complete, bird])
    dog = next(p for p in result if p["category"].endswith("dog"))
    assert dog["source"] == "global" and set(dog["sources"]) == {"global", "tile"}
    assert len(result) == 2 and dog["score"] == 0.7


def test_engine_escalation_is_bounded_and_legacy_profiles_are_identical(monkeypatch):
    eng = Engine(Settings(tokens={"test": "x" * 32}))
    calls = []

    def mock(img, threshold, detector):
        calls.append(img.size)
        return [
            {
                "box": [0.1, 0.1, 0.2, 0.2],
                "score": 0.8,
                "category": "object.animal.dog",
                "uncertain": False,
            }
        ]

    monkeypatch.setattr(eng, "_detect", mock)
    image = Image.new("RGB", (1536, 1024))
    _, meta = eng.detect_multiscale(image, Options(profile="fast", extended_vocabulary="off"))
    assert 1 < meta["detector_passes"] <= 10
    for legacy in ("fast", "balanced", "accurate", "maximum"):
        assert Options(profile=legacy).pipeline() == Options().pipeline()
        assert Options(profile=legacy).profile == "automatic"
    calls.clear()
    rows, meta = eng.detect_multiscale(
        image,
        Options(
            profile="maximum", tiling="on", tile_size=320, tile_budget=4, extended_vocabulary="off"
        ),
    )
    assert 1 < len(calls) <= 5 and len(meta["tiles"]) == len(calls) - 1
    assert all(0 <= v <= 1 for p in rows for v in p["box"])


def test_reject_unsafe_limits():
    for kwargs in (
        {"tile_budget": 17},
        {"tile_size": 10},
        {"tile_overlap": 0.9},
        {"object_threshold": float("nan")},
        {"custom_labels": ("x",) * 17},
        {"detector": "untrusted"},
        {"extended_budget": 13},
        {"extended_threshold": float("nan")},
        {"extended_vocabulary": "unknown"},
    ):
        with pytest.raises(ValueError):
            Options(**kwargs)
