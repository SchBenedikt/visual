"""Structural integration tests; optional native model inference is a separate gate."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts import train_multiview_admission as frozen
from visual_core.config import Settings
from visual_core.engine import Engine, Options
from visual_core.multiview_research import (
    IntegratedMultiviewResearchEngine,
    admitted,
    features,
    load_head,
)
from visual_core.taxonomy import object_id

HEAD = Path("docs/benchmarks/multiview-admission/head.json")


def detection(label, score=0.9, box=None, source="global", model="PekingU/rtdetr_r50vd"):
    return {
        "kind": "object",
        "category": object_id(label),
        "score": score,
        "box": box or [0.2, 0.2, 0.4, 0.4],
        "score_type": "detector_score",
        "model": model,
        "revision": "test-fixture",
        "source": source,
        "uncertain": score < 0.75,
    }


def test_exact_frozen_head_ranking_and_native_score_contract():
    row = detection("chair")
    lower = detection("chair", 0.54, [0.2, 0.21, 0.4, 0.42], "uniform")
    lower["tile"] = [0.1, 0.1, 0.6, 0.6]
    rows = [row, detection("person", 0.87, [0.5, 0.5, 0.9, 0.9])]
    raw = [*rows, lower]
    head = load_head(HEAD)
    x = features(rows, raw)
    assert np.array_equal(x, frozen.features(rows, raw))
    expected = frozen.rank({"pool": [{"predictions": rows}]}, [x], head, 0.50)[0]["predictions"]
    actual = admitted(rows, raw, head)
    assert actual
    for a, e in zip(actual, [r for r in expected if r["score"] >= 0.45], strict=True):
        assert a["score"] == e["original_detector_score"]
        assert np.isclose(a["admission_rank"], e["score"], rtol=0, atol=1e-14)
        assert a["score_type"] == "detector_score" and a["box"] == e["box"]
    assert "admission_rank" not in row


def test_head_fails_closed_and_no_user_selectable_mode(tmp_path):
    corrupted = tmp_path / "head.json"
    corrupted.write_bytes(HEAD.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="frozen admission head"):
        load_head(corrupted)
    assert "admission" not in Options.__dataclass_fields__
    assert "multiview" not in Options.__dataclass_fields__


def test_unmodified_default_detector_path_and_progress(monkeypatch, tmp_path):
    settings = Settings(tokens={"t": "x" * 32}, models=tmp_path)
    base, research = Engine(settings), IntegratedMultiviewResearchEngine(settings, HEAD)
    calls = []
    for runner in (base, research):

        def native(image, threshold, detector="detector"):
            calls.append((image.size, threshold, detector))
            return [detection("chair", 0.90)]

        monkeypatch.setattr(runner, "_detect", native)
    # Explicit unsupported overrides bypass the private research candidate.
    opts = Options(tiling="on", tile_budget=3, extended_vocabulary="off")
    with Image.new("RGB", (640, 480)) as im:
        p1, p2 = [], []
        a, b = base.detect_multiscale(im, opts, report_pass=p1.append)
        c, d = research.detect_multiscale(im, opts, report_pass=p2.append)
    assert a == c and p1 == p2
    for k in (
        "global_detections",
        "pre_merge",
        "post_merge",
        "tiles",
        "detector_passes",
        "extended_vocabulary",
    ):
        assert b[k] == d[k]
    assert "admission" not in d
    assert all(t == 0.45 for _, t, _ in calls)


def test_optional_model_paths_preserve_distinct_open_classes_and_person_hints(
    monkeypatch, tmp_path
):
    from visual_core import engine

    settings = Settings(tokens={"t": "x" * 32}, models=tmp_path)
    research = IntegratedMultiviewResearchEngine(settings, HEAD)
    person = detection("person", 0.97, [0.1, 0.1, 0.35, 0.8])
    furniture = detection("chair", 0.95)
    mural = dict(
        detection("mural", 0.67, [0.0, 0.0, 0.7, 0.7], "dino", "grounding-fixture"),
        score_type="open_vocabulary_raw_score",
    )
    glasses = dict(
        detection("sunglasses", 0.64, [0.11, 0.11, 0.23, 0.26], "owl", "owl-fixture"),
        score_type="open_vocabulary_raw_score",
    )
    hints = []
    passes = []
    monkeypatch.setattr(research, "_detect", lambda *a: [person, furniture])

    def dino(image, options, dynamic, people_regions, report_pass):
        hints.append(people_regions)
        report_pass(1)
        return [mural], {"passes": 1, "status": "fixture"}

    def owl(runner, image, opts, dynamic, people_regions, report_pass):
        hints.append(people_regions)
        report_pass(1)
        return [glasses], {"passes": 1}

    monkeypatch.setattr(research, "detect_extended", dino)
    monkeypatch.setattr(engine, "detect_owl_extended", owl)
    with Image.new("RGB", (460, 440)) as im:
        rows, detail = research.detect_multiscale(
            im, Options(source_specialization=True), report_pass=passes.append
        )
    assert hints == [[person["box"]], [person["box"]]]
    assert any(r["category"] == mural["category"] and r["score"] == mural["score"] for r in rows)
    assert any(
        r["category"] == glasses["category"] and r["score"] == glasses["score"]
        for r in detail["_specialized_rows"]
    )
    assert detail["admission"]["native_score_unchanged"] is True
    assert passes == [1, 2, 3]
    assert detail["detector_passes"] == 3
    assert not any("admission_rank" in r for r in (mural, glasses))


def test_exact_visibility_reason_annotations_are_not_new_thresholds():
    from scripts.analyze_integrated_visibility import decisions

    hidden_person = dict(detection("person", 0.62), evidence_level="not_assessed")
    assert decisions(hidden_person) == [
        "native_score_below_strong_primary_convention",
        "person_excluded_from_crop_embedding",
    ]
    supported = dict(hidden_person, category=object_id("chair"), evidence_level="crop_supported")
    assert decisions(supported) == []
    contradicted = dict(
        detection("chair", 0.93),
        evidence_level="contradicted",
        crop_evidence={"raw_similarity_margin": -0.1},
    )
    assert "strong_crop_semantic_disagreement" in decisions(contradicted)
    assert "evidence_contradicted" in decisions(contradicted)
