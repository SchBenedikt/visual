import hashlib

import numpy as np
import pytest
from PIL import Image

from scripts import evaluate_bulk_multisource as study
from scripts.evaluate_bulk_hybrid import CapturedPrimary
from visual_core.config import Settings
from visual_core.engine import Options
from visual_core.taxonomy import object_id


def detection(model, score, label="chair", box=None, source="global"):
    return {
        "kind": "object",
        "category": object_id(label),
        "score": score,
        "model": model,
        "revision": "fixture",
        "source": source,
        "box": box or [0.2, 0.2, 0.4, 0.4],
        "score_type": "detector_score",
        "uncertain": score < 0.75,
    }


class FakePrimary:
    def _detect(self, image, threshold):
        return [detection("RT", 0.95), detection("RT", 0.35, "person", [0.5, 0.5, 0.75, 0.9])]


class FakeRF:
    def detect(self, image):
        return [
            detection(study.rf_model.MODEL, 0.85),
            detection(study.rf_model.MODEL, 0.82, "dog", [0.6, 0.6, 0.8, 0.8]),
        ], 0


def test_native_pool_preserves_primary_score_threshold_and_independent_geometry():
    with Image.new("RGB", (640, 480)) as im:
        pools, timing = study.native_pools(FakePrimary(), FakeRF(), im)
    assert all(r["score"] >= 0.45 for r in pools["baseline"])
    assert any(r["model"] == study.rf_model.MODEL for r in pools["candidate_raw"])
    assert any(r["category"] == object_id("dog") for r in pools["pool"])
    assert timing["candidate_passes"] <= 23
    assert timing["people_regions"] == []  # below original native .45 threshold
    assert all(0 <= coord <= 1 for p in pools["candidate_raw"] for coord in p["box"])


def test_cross_model_support_features_and_no_score_inflation():
    r = detection("RT", 0.8)
    w = detection(study.rf_model.MODEL, 0.7)
    row = {
        "image_id": 1,
        "width": 100,
        "height": 100,
        "pools": {"pool": [r], "candidate_raw": [r, w]},
    }
    x = study.features([r], [r, w])
    assert x.shape == (1, 94)
    assert x[0, study.FEATURES.index("cross_detector_support_iou")] == 1.0
    assert x[0, study.FEATURES.index("cross_detector_support_score")] == 0.7
    head = {"mu": np.zeros(94), "scale": np.ones(94), "coef": np.r_[np.zeros(94), 10.0]}
    a = study.admitted([row], head, {"weight": 1.0, "threshold": 0.9})[0]["predictions"][0]
    assert (
        a["score"] == 0.8
        and a["bulk_admission_rank"] > 0.9
        and a["score_type"] == "detector_score"
        and a["category"] == r["category"]
    )
    assert "bulk_admission_rank" not in r


def test_checkpoint_limit_never_returns_partial_metrics(tmp_path, monkeypatch):
    captures = tmp_path / "captures"
    captures.mkdir()
    groups = []
    for i in [1, 2]:
        p = captures / f"{i}.image"
        Image.new("RGB", (64, 64)).save(p, format="JPEG")
        groups.append({"image_id": i, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    engine = FakePrimary()
    engine.settings = Settings(tokens={"t": "x" * 32})
    monkeypatch.setattr(study, "valid_disk", lambda *args: None)
    target = tmp_path / "checkpoints"
    assert study.capture(groups, captures, engine, FakeRF(), target, [1], 15) is None
    assert len(list(target.glob("*.json"))) == 1
    finished = study.capture(groups, captures, engine, FakeRF(), target, [1], 15)
    assert len(finished) == 2
    (captures / "1.image").write_bytes(b"not original bytes")
    with pytest.raises(ValueError, match="Source mismatch"):
        study.capture(groups, captures, engine, FakeRF(), target, [1], 15)


def test_hybrid_primary_seam_copies_verified_native_geometry(tmp_path):
    engine = CapturedPrimary(Settings(tokens={"t": "x" * 32}, models=tmp_path))
    r = detection("RT", 0.85)
    engine.current = {
        "width": 100,
        "height": 100,
        "pools": {"baseline": [r], "candidate_raw": [r]},
        "timing": {
            "baseline_passes": 1,
            "candidate_passes": 2,
            "people_regions": [],
            "global_detections": 1,
            "pre_merge": 1,
            "uniform_tiles": [],
            "fine_tiles": [],
        },
    }
    with Image.new("RGB", (100, 100)) as im:
        progress = []
        rows, people, detail = engine._primary_detections(im, Options(), progress.append)
        assert rows == [r] and progress == [1] and detail["passes"] == 1
        rows[0]["score"] = 0.1
        assert r["score"] == 0.85
        with pytest.raises(ValueError):
            engine._primary_detections(im, Options(tiling="off"))
