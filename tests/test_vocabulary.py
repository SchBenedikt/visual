import pytest
from PIL import Image

from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.taxonomy import CATEGORIES, normalize_query
from visual_core.tiling import fuse
from visual_core.vocabulary import DISCOVERY, GROUPS, MAX_PASSES, canonical_label


@pytest.fixture
def engine(tmp_path):
    return Engine(Settings(models=tmp_path, tokens={"test": "x" * 32}))


def test_taxonomy_and_literal_aliases():
    for _, group in GROUPS:
        for category, aliases in group.items():
            assert category in CATEGORIES
            assert all(canonical_label(alias, group) == category for alias in aliases)
    wearables = GROUPS[1][1]
    assert canonical_label("sun glasses", wearables) == "object.accessory.sunglasses"
    assert canonical_label("sunglasses and headphones", wearables) is None
    assert canonical_label("tree", wearables) is None
    assert normalize_query("Hund") == "dog"
    assert all(k in CATEGORIES for k in DISCOVERY)


def test_missing_extension_explicit_status(engine):
    image = Image.new("RGB", (1000, 900))
    rows, meta = engine.detect_extended(image, Options())
    assert rows == [] and meta["status"] == "missing_model" and meta["warnings"]
    with pytest.raises(RuntimeError, match="model missing"):
        engine.detect_extended(image, Options(extended_vocabulary="required"))
    _, meta = engine.detect_extended(image, Options(extended_vocabulary="off"))
    assert meta["status"] == "disabled" and meta["passes"] == 0


def test_grounding_pass_budget_focused_aliases_and_dynamic(engine, monkeypatch):
    monkeypatch.setattr(engine, "extended_model_present", lambda: True)
    calls = []

    def detect(image, labels, threshold):
        calls.append((image.size, labels))
        return [
            {
                "label": label,
                "category": "object.custom." + label.replace(" ", "_"),
                "box": [0.1, 0.2, 0.3, 0.4],
                "score": 0.55,
                "uncertain": True,
                "source": "open_vocabulary",
                "kind": "object",
            }
            for label in (labels[0], "sunglasses and headphones")
        ]

    monkeypatch.setattr(engine, "detect_custom", detect)
    dynamic = [{"category": "object.clothing.jacket", "raw_score": 0.6}]
    rows, meta = engine.detect_extended(Image.new("RGB", (1440, 1000)), Options(), dynamic)
    assert 0 < meta["passes"] == len(calls) <= MAX_PASSES
    assert "image_conditioned" in meta["groups"] and "wearables_focus" in meta["groups"]
    assert meta["discovery_candidates"] == dynamic
    assert any(r["category"] == "object.clothing.jacket" for r in rows)
    assert not any("and headphones" in r["label"] for r in rows)
    assert all(r["uncertain"] for r in rows)
    assert all(0 <= v <= 1 for r in rows for v in r["box"])
    assert any(r["source"] == "open_vocabulary_tile" for r in rows)


def test_person_suppression_and_cross_model_dedup(engine, monkeypatch):
    monkeypatch.setattr(
        engine,
        "_detect",
        lambda *args: [
            {
                "category": "object.other.person",
                "box": [0, 0, 0.4, 0.4],
                "score": 0.9,
                "uncertain": False,
            },
            {
                "category": "object.animal.dog",
                "box": [0.5, 0.5, 0.9, 0.9],
                "score": 0.9,
                "uncertain": False,
            },
        ],
    )
    rows, _ = engine.detect_multiscale(
        Image.new("RGB", (320, 320)), Options(detect_people=False, extended_vocabulary="off")
    )
    assert [r["category"] for r in rows] == ["object.animal.dog"]
    row = {
        "category": "object.animal.bird",
        "score": 0.4,
        "box": [0.1, 0.1, 0.2, 0.2],
        "uncertain": True,
        "source": "global",
        "score_type": "detector_score",
    }
    other = dict(row, score=0.9, source="open_vocabulary", score_type="open_vocabulary_raw_score")
    tree = dict(other, category="object.nature.tree")
    fused = fuse([row, other, tree])
    assert len(fused) == 2
    bird = next(r for r in fused if r["category"].endswith("bird"))
    assert bird["score"] == 0.4 and set(bird["sources"]) == {"global", "open_vocabulary"}


def test_default_model_set_and_material_types():
    from visual_core.model_registry import DEFAULT_MODELS, REQUIRED_MODELS

    assert "open_vocabulary" in DEFAULT_MODELS and "open_vocabulary" not in REQUIRED_MODELS
    assert "material.surface.brick" in CATEGORIES
    assert CATEGORIES["material.surface.brick"]["parent"] == "material.surface"


def test_narrow_conflict_suppression_preserves_overlapping_parts():
    from visual_core.tiling import suppress_conflicts

    bird = {
        "category": "object.animal.bird",
        "score": 0.9,
        "box": [0.1, 0.1, 0.3, 0.3],
        "score_type": "detector_score",
    }
    insect = dict(
        bird, category="object.nature.insect", score=0.5, score_type="open_vocabulary_raw_score"
    )
    other_insect = dict(insect, box=[0.5, 0.5, 0.7, 0.7])
    branch = dict(insect, category="object.nature.branch")
    rows, rejected = suppress_conflicts([bird, insect, other_insect, branch])
    assert len(rows) == 3 and rejected[0]["category"] == "object.nature.insect"
    assert other_insect in rows and branch in rows


def test_ensure_missing_and_invalid_model(monkeypatch, tmp_path):
    from visual_core import model_registry as registry

    calls = []
    monkeypatch.setattr(registry, "download", lambda root, key: calls.append(("download", key)))
    monkeypatch.setattr(
        registry, "verify", lambda root, key: (_ for _ in ()).throw(RuntimeError("bad manifest"))
    )
    registry.ensure(tmp_path, "open_vocabulary")
    assert calls == [("download", "open_vocabulary")]
    dest = tmp_path / "grounding-dino-tiny"
    dest.mkdir()
    (dest / "visual-manifest.json").write_text("{}")
    with pytest.raises(RuntimeError, match="bad manifest"):
        registry.ensure(tmp_path, "open_vocabulary")
    assert len(calls) == 1
