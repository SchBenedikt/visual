from PIL import Image, ImageDraw

from scripts.evaluate_adaptive_proposals import (
    adaptive_plan,
    augment,
    corroborated,
    expanded_tile,
    gate,
    infer,
    uniform_plan,
)
from visual_core.tiling import Tile


def proposal(box, score=0.8, category="object.other.person", clipped=False):
    return {
        "kind": "object",
        "category": category,
        "box": box,
        "score": score,
        "uncertain": score < 0.75,
        "score_type": "detector_score",
        "edge_truncated": clipped,
    }


def test_adaptive_plan_deterministic_bounded_distinct_and_inside_original():
    with Image.new("RGB", (1920, 1000), "black") as img:
        draw = ImageDraw.Draw(img)
        for x in range(1200, 1800, 8):
            draw.line((x, 200, x, 800), fill="white", width=2)
        hints = [proposal([0.75, 0.3, 0.77, 0.35], 0.6)]
        pairs = adaptive_plan(img, hints)
        assert pairs == adaptive_plan(img, hints)
        assert 1 <= len(pairs) <= 2
        for tile, context in pairs:
            assert tile != context
            assert 0 <= context.left <= tile.left < tile.right <= context.right <= img.width
            assert 0 <= context.top <= tile.top < tile.bottom <= context.bottom <= img.height
        assert expanded_tile(Tile(0, 0, 480, 200), 1920, 1000).left == 0
    with Image.new("RGB", (100, 100)) as tiny:
        assert adaptive_plan(tiny, []) == []


def test_uniform_retains_existing_production_trigger():
    with Image.new("RGB", (640, 480)) as img:
        assert not uniform_plan(img, [proposal([0, 0, 0.8, 0.8], 0.9)])
        assert uniform_plan(img, [proposal([0.2, 0.3, 0.24, 0.35], 0.8)])
        assert uniform_plan(img, [])
    with Image.new("RGB", (1000, 500)) as img:
        assert uniform_plan(img, [proposal([0, 0, 0.8, 0.8], 0.9)])


def test_same_class_and_nonclipped_corroboration_keeps_original_score():
    fine = proposal([0.1, 0.1, 0.2, 0.2], 0.61)
    context = proposal([0.11, 0.11, 0.21, 0.21], 0.95)
    assert corroborated([fine], [context]) == [dict(fine, source="adaptive_detail")]
    assert not corroborated([fine], [dict(context, category="object.vehicle.car")])
    assert not corroborated([fine], [dict(context, edge_truncated=True)])
    assert not corroborated([dict(fine, edge_truncated=True)], [context])
    assert not corroborated([fine], [proposal([0.5, 0.5, 0.6, 0.6])])


def test_candidate_never_replaces_baseline_or_collapses_part_whole():
    base = proposal([0.1, 0.1, 0.2, 0.2], 0.62)
    duplicate = proposal([0.1, 0.1, 0.2, 0.2], 0.99)
    other = proposal([0.1, 0.1, 0.2, 0.2], 0.9, "object.vehicle.car")
    added = proposal([0.5, 0.5, 0.6, 0.6], 0.7)
    output = augment([base], [duplicate, other, added, added])
    assert output[0] == base and output[0] is base
    assert len(output) == 3
    assert {x["category"] for x in output} == {base["category"], other["category"]}
    assert 0.99 not in [x["score"] for x in output]


def test_actual_pass_budget_and_raw_pool_unique(monkeypatch):
    from scripts import evaluate_adaptive_proposals as script

    left = Tile(0, 0, 320, 320)
    right = Tile(100, 0, 420, 320)
    monkeypatch.setattr(script, "uniform_plan", lambda *_: [left])
    monkeypatch.setattr(script, "adaptive_plan", lambda *_: [(left, right), (left, right)])

    class Fake:
        def __init__(self):
            self.calls = 0

        def _detect(self, image, floor):
            self.calls += 1
            return [proposal([0.2, 0.2, 0.3, 0.3])]

    engine = Fake()
    with Image.new("RGB", (640, 480)) as image:
        rows, t = infer(engine, image)
    assert engine.calls == 3 == t["candidate_passes"]
    assert t["baseline_passes"] == 2
    assert t["raw_detail_count"] == 1
    assert len(rows["candidate_raw"]) == 3
    assert rows["candidate"][: len(rows["baseline"])] == rows["baseline"]


def test_gate_rejects_recall_only_gain():
    def report(tp, precision, recall, small=0.4, ap=0.5):
        return {
            "fixed_score": {
                "by_area": {
                    "all": {"tp": tp, "precision": precision, "recall": recall},
                    "small": {"recall": small},
                }
            },
            "metrics": {"AP": ap},
        }

    base = report(30, 0.8, 0.6)
    assert not gate(base, report(33, 0.77, 0.66))["passed"]
    assert not gate(base, report(33, 0.83, 0.66, small=0.39))["passed"]
    assert not gate(base, report(33, 0.83, 0.66, ap=0.49))["passed"]
    assert gate(base, report(33, 0.83, 0.66, small=0.42, ap=0.51))["passed"]


def test_selection_excludes_previous_ids_hashes_and_near_duplicate_pixels(tmp_path, monkeypatch):
    import hashlib
    import io
    import json

    import numpy as np

    from scripts import evaluate_adaptive_proposals as script
    from scripts.train_region_probe import fingerprint

    rows = []
    rng = np.random.default_rng(42)
    for i in range(12):
        with Image.fromarray(rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)) as image:
            data = io.BytesIO()
            image.save(data, format="PNG")
            rows.append({"image_id": i, "image": {"bytes": data.getvalue()}})
    # Another ID sharing the held-out photo bytes, and identical pixels with
    # a different PNG compression level (hash differs but dHash is identical).
    rows[10]["image"]["bytes"] = rows[1]["image"]["bytes"]
    with Image.open(io.BytesIO(rows[1]["image"]["bytes"])) as duplicate:
        data = io.BytesIO()
        duplicate.save(data, format="PNG", compress_level=0)
        rows[11]["image"]["bytes"] = data.getvalue()
        previous_dhash = f"{fingerprint(duplicate):016x}"
    assert rows[11]["image"]["bytes"] != rows[1]["image"]["bytes"]

    class Table:
        def __init__(self, value):
            self.value = value

        def __getitem__(self, key):
            return Table([row[key] for row in self.value])

        def to_pylist(self):
            return self.value

        def slice(self, offset, length):
            return Table(self.value[offset : offset + length])

    prior = {
        "excluded_image_ids": [2],
        "splits": {
            "test": [
                {
                    "image_id": 1,
                    "sha256": hashlib.sha256(rows[1]["image"]["bytes"]).hexdigest(),
                    "dhash": previous_dhash,
                }
            ]
        },
    }
    (tmp_path / "proposal-verifier-selection.json").write_text(json.dumps(prior))
    monkeypatch.setattr(script, "prior_references", lambda _: ({0}, set(), set(), {}))
    annotations = {"images": [{"id": i, "width": 50, "height": 40} for i in range(12)]}
    selected = script.select_images(
        Table(rows), annotations, tmp_path, {"validation": 2, "test": 3}
    )
    assert selected == script.select_images(
        Table(rows), annotations, tmp_path, {"validation": 2, "test": 3}
    )
    ids = {row["image_id"] for split in selected["splits"].values() for row in split}
    assert len(ids) == 5
    assert not ids & {0, 1, 2, 10, 11}
    assert selected["minimum_dhash_distance_to_prior"] > 4
    assert selected["minimum_selected_dhash_distance"] > 4


def test_replay_equivalence_only_allows_numerical_roundoff():
    from scripts.replay_adaptive_proposals import equivalent

    assert equivalent({"metric": [0.5, 123, True]}, {"metric": [0.500000000000001, 123, True]})
    assert not equivalent({"metric": [0.5, 123, True]}, {"metric": [0.5001, 123, True]})
    assert not equivalent({"count": 123}, {"count": 124})
    assert not equivalent({"enabled": False}, {"enabled": 0})
    assert not equivalent([1, 2], [2, 1])
