import numpy as np
import pytest
from PIL import Image

from scripts.train_region_probe import combine, fingerprint, metrics, pixel_box, train_head
from visual_core.source_specialization import COCO_NAMES


def test_region_head_is_supervised_and_leaves_untrained_classes_unchanged():
    # Distinct geometry, with deliberately unhelpful zero-shot class directions.
    features = np.array([[1.0, 0.0]] * 6 + [[0.0, 1.0]] * 6)
    labels = np.array([0] * 6 + [1] * 6)
    classes, weights = train_head(features, labels)
    text = np.zeros((len(COCO_NAMES), 2))
    text[0], text[1] = [0.0, 1.0], [1.0, 0.0]
    baseline = combine(features, text, classes, weights, 0.0)
    candidate = combine(features, text, classes, weights, 1.0)
    assert np.array_equal(classes, [0, 1])
    assert np.array_equal(baseline[:, 2:], candidate[:, 2:])
    assert metrics(baseline, labels, np.ones(12))["top1"] == 0.0
    assert metrics(candidate, labels, np.ones(12))["top1"] == 1.0


def test_training_requires_support_and_reports_missing_strata():
    with pytest.raises(ValueError, match="Insufficient classes"):
        train_head(np.ones((5, 2)), np.zeros(5))
    score = np.zeros((2, len(COCO_NAMES)))
    result = metrics(score, np.array([0, 1]), np.array([1, 100000]))
    assert result["correct"] == 1
    assert result["macro_top1"] == 0.5
    assert result["size"]["medium"] == {"n": 0, "correct": 0, "accuracy": None}


def test_region_crop_clamps_padding_and_hash_is_deterministic():
    assert pixel_box([1, 1, 99, 99], 100, 100) == (0, 0, 100, 100)
    with pytest.raises(ValueError):
        pixel_box([0, 0, 0, 1], 100, 100)
    with Image.new("RGB", (12, 12), "white") as image:
        assert fingerprint(image) == fingerprint(image.copy()) == 0


def test_relabel_keeps_geometry_scores_and_refuses_duplicate():
    from scripts.evaluate_region_probe_detector import relabel
    from visual_core.taxonomy import object_id

    x = np.array([[1.0, 0.0]] * 6 + [[0.0, 1.0]] * 6)
    y = np.array([0] * 6 + [1] * 6)
    classes, weights = train_head(x, y)
    text = np.zeros((len(COCO_NAMES), 2))
    text[0], text[1] = [0.0, 1.0], [1.0, 0.0]
    source = {"category": object_id(COCO_NAMES[1]), "score": 0.5, "box": [0.1, 0.1, 0.4, 0.4]}
    rule = {"weight": 1.0, "score_ceiling": 0.75, "margin": 0.5}
    result = relabel([source], x[:1], text, classes, weights, rule)[0]
    assert result["category"] == object_id(COCO_NAMES[0])
    assert result["box"] == source["box"] and result["score"] == source["score"]
    assert result["original_category"] == source["category"]
    other = {"category": object_id(COCO_NAMES[0]), "score": 0.9, "box": [0.1, 0.1, 0.4, 0.4]}
    assert relabel([source, other], x[:2], text, classes, weights, rule) == [source, other]


def test_gate_rejects_small_object_regressions_and_no_gain():
    from scripts.evaluate_region_probe_detector import choose_rule

    def result(tp, small):
        return {
            "changes": 2,
            "fixed_score": {
                "by_area": {
                    "all": {"precision": tp / 10, "recall": tp / 10, "tp": tp, "f1": tp / 10},
                    "small": {"recall": small},
                }
            },
        }

    base = result(5, 0.5)
    assert choose_rule(base, [({"r": 1}, result(7, 0.4)), ({"r": 2}, result(6, 0.5))]) is None
    assert choose_rule(base, [({"r": 3}, result(7, 0.5))]) == {"r": 3}


def test_long_tail_metrics_distinguish_rare_and_untrained():
    from scripts.train_lvis_region_probe import metrics as lvis_metrics

    categories = [{"name": "rare", "frequency": "r"}, {"name": "frequent", "frequency": "f"}]
    result = lvis_metrics(
        np.array([[0.9, 0.1], [0.3, 0.7], [0.3, 0.7]]),
        np.array([0, 1, 0]),
        np.array([10, 10000, 500]),
        categories,
        np.array([0]),
    )
    assert result["rare"]["top1"] == 0.5
    assert result["untrained"]["top1"] == 1.0
    assert result["common"]["top1"] is None
    assert result["macro_top1"] == 0.75
