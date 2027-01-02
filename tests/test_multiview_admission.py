import numpy as np

from scripts.train_multiview_admission import FEATURES, features, fit, rank
from visual_core.source_specialization import COCO_NAMES
from visual_core.taxonomy import object_id


def proposal(label, score, box, source="global", tile=None, truncated=False):
    row = {
        "kind": "object",
        "category": object_id(label),
        "score": score,
        "box": box,
        "source": source,
        "edge_truncated": truncated,
    }
    if tile is not None:
        row["tile"] = tile
    return row


def test_source_evidence_distinguishes_independent_views_and_crop_fragments():
    small = proposal("person", 0.6, [0.2, 0.2, 0.4, 0.4], "fine", [0, 0, 0.5, 0.5])
    same_view = dict(small)
    supporting = proposal("person", 0.9, [0.2, 0.2, 0.4, 0.4], "uniform", [0, 0, 0.8, 0.8])
    truncated = proposal("person", 0.99, [0.2, 0.2, 0.4, 0.4], "fine", [0.2, 0.2, 0.8, 0.8], True)
    parent = proposal("person", 0.95, [0.1, 0.1, 0.6, 0.6])
    rival = proposal("dog", 0.91, small["box"])
    names = {name: i for i, name in enumerate(FEATURES)}
    x = features([small], [small, same_view, supporting, truncated, parent, rival])
    assert x.shape == (1, len(FEATURES) + len(COCO_NAMES))
    assert (
        x[0, names["fine_support"]] == 0
    )  # neither a duplicate in the same view nor a clipped crop counts
    assert x[0, names["uniform_support"]] == 0.9
    assert x[0, names["larger_same_class_containment"]] == 1
    assert x[0, names["higher_different_class_overlap"]] == 1
    assert np.isfinite(x).all()
    assert features([], []).shape == (0, len(FEATURES) + len(COCO_NAMES))


def test_learned_rank_retains_native_scores_geometry_and_labels():
    a = proposal("person", 0.9, [0.1, 0.1, 0.5, 0.5])
    b = proposal("person", 0.5, [0.1, 0.1, 0.2, 0.2], "fine", [0, 0, 0.5, 0.5])
    rows = [a, b]
    x = features(rows, rows)
    head = fit(np.concatenate([x] * 16), np.tile([1, 0], 16))
    data = {"pool": [{"image_id": 1, "width": 100, "height": 100, "predictions": rows}]}
    assert rank(data, [x], head, 0.0) == data["pool"]
    result = rank(data, [x], head, 1.0)[0]["predictions"]
    for old, new in zip(rows, result, strict=True):
        assert old["box"] == new["box"] and old["category"] == new["category"]
        assert new["original_detector_score"] == old["score"]
        assert new["score_type"] == "experimental_learned_rank_not_calibrated_probability"
    assert "original_detector_score" not in a
    assert result[0]["score"] > result[1]["score"]


def test_finer_proposal_views_cover_image_and_preserve_global_and_tiled_baseline():
    from PIL import Image

    from scripts.train_multiview_admission import FINE_BUDGET, infer

    class Detector:
        def __init__(self):
            self.passes = 0

        def _detect(self, image, threshold):
            self.passes += 1
            return [
                dict(
                    proposal("person", 0.6, [0.2, 0.2, 0.4, 0.4]),
                    uncertain=True,
                    score_type="detector_score",
                )
            ]

    detector = Detector()
    with Image.new("RGB", (640, 480)) as im:
        pools, timing = infer(detector, im)
    assert len(timing["fine_tiles"]) <= FINE_BUDGET
    assert timing["candidate_passes"] == detector.passes
    assert timing["baseline_passes"] == 1 + len(timing["uniform_tiles"])
    assert pools["candidate_raw"][: len(pools["baseline_raw"])] == pools["baseline_raw"]
    assert any(r["source"] == "fine" for r in pools["candidate_raw"])
    # Full coverage includes every original pixel, not only selected hotspots.
    coverage = np.zeros((480, 640), dtype=bool)
    for x1, y1, x2, y2 in timing["fine_tiles"]:
        coverage[y1:y2, x1:x2] = True
    assert coverage.all()


def test_rf_model_native_placeholder_not_falsely_mapped():
    from types import SimpleNamespace

    from PIL import Image

    from scripts.evaluate_rf_detr import normalize

    class Box:
        def __init__(self, coords):
            self.coords = np.asarray(coords)

        def cpu(self):
            return self

        def numpy(self):
            return self.coords

    model = SimpleNamespace(config=SimpleNamespace(id2label={0: "N/A", 1: "person", 2: "dog"}))
    result = {
        "scores": [0.99, 0.85, 0.7],
        "labels": [0, 1, 2],
        "boxes": [Box([0, 0, 20, 20]), Box([-4, 10, 110, 50]), Box([55, 20, 55, 50])],
    }
    with Image.new("RGB", (100, 50)) as image:
        actual, unknown = normalize(result, model, image)
    assert unknown == 1
    assert len(actual) == 1
    assert actual[0]["category"] == object_id("person")
    assert actual[0]["box"] == [0, 0.2, 1, 1]
    assert actual[0]["score"] == 0.85
