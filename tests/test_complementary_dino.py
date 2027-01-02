"""Deterministic research rules, not synthetic accuracy claims."""

from scripts.evaluate_complementary_dino import normalize_dino, stable_candidates, union
from visual_core.taxonomy import object_id


def row(score, label="bottle", box=None):
    return {
        "kind": "object",
        "label": label,
        "category": object_id(label),
        "box": box or [0.2, 0.1, 0.5, 0.6],
        "score": score,
    }


def test_exact_mapping_and_flip():
    rows, unknown = normalize_dino([row(0.7), row(0.9, "red bicycle")], True)
    assert unknown == 1
    assert rows[0]["category"] == object_id("bottle")
    assert rows[0]["box"] == [0.5, 0.1, 0.8, 0.6]
    assert rows[0]["score"] == 0.7


def test_corroboration_requires_same_label_and_geometry():
    first = row(0.65)
    second = row(0.72)
    assert stable_candidates([first], [second])[0]["score"] == second["score"]
    assert stable_candidates([first], [second])[0]["box"] == second["box"]
    assert stable_candidates([first], [row(0.9, "cup")]) == []
    assert stable_candidates([first], [row(0.9, box=[0.6, 0.1, 0.9, 0.4])]) == []


def test_union_preserves_strong_and_only_replaces_weak_with_native_above_operating():
    strong = row(0.6)
    weaker = row(0.4)
    new = row(0.8)
    assert union([strong], [new]) == [strong]
    assert union([weaker], [row(0.49)]) == [weaker]
    result = union([weaker], [new])
    assert len(result) == 1 and result[0]["score"] == new["score"]
    assert result[0]["box"] == new["box"]
    distinct = row(0.6, "cup")
    result = union([strong], [distinct])
    assert len(result) == 2 and result[0] == strong
    assert result[1]["category"] == distinct["category"]
