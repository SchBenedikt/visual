import json

import numpy as np
import pytest

from scripts.train_proposal_verifier import (
    fit,
    official_training_targets,
    passes,
    predict,
    proposal_features,
    records,
)
from visual_core.source_specialization import COCO_NAMES
from visual_core.taxonomy import object_id


def detection(name, score, box):
    return {"category": object_id(name), "kind": "object", "score": score, "box": box}


def test_proposal_features_distinguish_duplicate_without_truth():
    rows = [
        detection("person", 0.9, [0.1, 0.1, 0.5, 0.5]),
        detection("person", 0.6, [0.1, 0.1, 0.5, 0.5]),
        detection("bicycle", 0.7, [0.1, 0.1, 0.5, 0.5]),
    ]
    text = np.zeros((len(COCO_NAMES), 3))
    text[COCO_NAMES.index("person"), 0] = 1
    text[COCO_NAMES.index("bicycle"), 1] = 1
    features, expanded = proposal_features(rows, np.eye(3), text)
    assert features.shape == (3, 94)
    assert expanded.shape == (3, 97)
    assert features[0, 10] == 0
    assert features[1, 10] == 1
    assert features[2, 10] == 0 and features[2, 11] == 1
    assert np.isfinite(features).all()
    assert proposal_features([], np.empty((0, 3)), text)[1].shape == (0, 97)


def test_supervised_verifier_preserves_original_box_class_and_score_metadata():
    rows = [
        detection("person", 0.8, [0.1, 0.1, 0.5, 0.5]),
        detection("person", 0.6, [0.1, 0.1, 0.5, 0.5]),
    ]
    text = np.ones((len(COCO_NAMES), 2))
    features = proposal_features(rows, np.array([[1, 0], [1, 0]]), text)
    x = np.concatenate([features[0]] * 20)
    y = np.tile([1, 0], 20)
    learned = fit(x, y)
    scores = predict(features[0], learned)
    assert scores[0] > scores[1]
    outputs = [
        {"image_id": 1, "width": 100, "height": 100, "predictions": rows, "features": features}
    ]
    assert records(outputs)[0]["predictions"] == rows
    result = records(outputs, learned, 1.0, 0)[0]["predictions"]
    for original, candidate in zip(rows, result, strict=True):
        assert candidate["box"] == original["box"] and candidate["category"] == original["category"]
        assert candidate["original_detector_score"] == original["score"]
        assert candidate["score_type"] == "experimental_learned_rank_not_calibrated_probability"
    assert "original_detector_score" not in rows[0]
    with pytest.raises(ValueError, match="requires both"):
        fit(x, np.ones(len(x)))


def test_official_training_labels_include_duplicate_wrong_class_background_and_crowd(tmp_path):
    pytest.importorskip("pycocotools")
    data = {
        "info": {},
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "bicycle"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 40, 40],
                "area": 1600,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [60, 60, 40, 40],
                "area": 1600,
                "iscrowd": 1,
            },
        ],
    }
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(data))
    rows = [
        detection("person", 0.9, [0, 0, 0.4, 0.4]),
        detection("person", 0.8, [0, 0, 0.4, 0.4]),
        detection("bicycle", 0.7, [0, 0, 0.4, 0.4]),
        detection("person", 0.6, [0.7, 0.7, 0.9, 0.9]),
        detection("person", 0.5, [0.6, 0.0, 0.9, 0.3]),
    ]
    outputs = [{"image_id": 1, "width": 100, "height": 100, "predictions": rows}]
    labels, types = official_training_targets(
        outputs, path, {object_id("person"): 1, object_id("bicycle"): 2}
    )
    assert labels.tolist() == [1, 0, 0, -1, 0]
    assert types == {
        "true_positive": 1,
        "same_class_duplicate": 1,
        "wrong_class_overlap": 1,
        "officially_ignored_or_capped": 1,
        "background_or_unannotated": 1,
    }


def metric(tp, precision, recall, small, ap):
    return {
        "fixed_score": {
            "by_area": {
                "all": {"tp": tp, "precision": precision, "recall": recall},
                "small": {"recall": small},
            }
        },
        "metrics": {"AP": ap},
    }


def test_gate_demands_more_true_positives_without_precision_small_or_ap_regression():
    baseline = metric(10, 0.8, 0.5, 0.4, 0.4)
    assert passes(baseline, metric(12, 0.8, 0.6, 0.4, 0.4))
    assert not passes(baseline, metric(11, 0.8, 0.6, 0.4, 0.4))
    assert not passes(baseline, metric(12, 0.79, 0.6, 0.4, 0.4))
    assert not passes(baseline, metric(12, 0.8, 0.6, 0.39, 0.4))
    assert not passes(baseline, metric(12, 0.8, 0.6, 0.4, 0.39))


def test_paired_bootstrap_resamples_images_and_rejects_misaligned_groups():
    from scripts.analyze_proposal_verifier import paired_bootstrap

    baseline = {1: [4, 1, 1], 2: [4, 1, 1]}
    candidate = {1: [5, 0, 0], 2: [5, 0, 0]}
    result = paired_bootstrap(baseline, candidate, samples=200)
    assert result["f1"]["delta"] == pytest.approx(0.2)
    assert result["recall"]["percentile_95"] == pytest.approx([0.2, 0.2])
    with pytest.raises(ValueError, match="identical"):
        paired_bootstrap(baseline, {1: [5, 0, 0]})


def test_illustrations_choose_distinct_cases_only_from_eligible_licenses():
    from scripts.illustrate_proposal_verifier import select_cases

    analysis = {
        "images": {
            "1": {"baseline": [2, 1, 1], "candidate": [3, 0, 0]},
            "2": {"baseline": [3, 0, 0], "candidate": [2, 1, 1]},
            "3": {"baseline": [20, 10, 5], "candidate": [20, 10, 5]},
            "4": {"baseline": [0, 9, 10], "candidate": [10, 0, 0]},
        }
    }
    result = select_cases(analysis, {1, 2, 3})
    assert [row[1][0] for row in result] == [1, 2, 3]
    with pytest.raises(ValueError, match="Too few"):
        select_cases(analysis, {1, 2})


def test_score_match_agreement_is_counted_without_empty_bin_inflation():
    from scripts.analyze_proposal_verifier import reliability

    result = reliability([0.0, 0.2, 0.8, 1.0], [0, 0, 1, 1])
    assert result["ece"] == pytest.approx(0.1)
    assert result["brier"] == pytest.approx(0.02)
    assert sum(row["n"] for row in result["bins"]) == 4
    assert result["bins"][-1]["n"] == 1
    assert reliability([], [])["ece"] is None
    with pytest.raises(ValueError, match="Invalid"):
        reliability([1.2], [1])


def test_threshold_ablation_prefers_valid_gate_over_better_f1_with_precision_loss():
    from scripts.evaluate_proposal_threshold_ablation import choose_threshold

    def m(tp, p, r, small, ap, f1):
        out = metric(tp, p, r, small, ap)
        out["fixed_score"]["by_area"]["all"]["f1"] = f1
        return out

    base = m(10, 0.8, 0.5, 0.4, 0.4, 0.6)
    attempts = [
        (0.4, m(15, 0.7, 0.75, 0.5, 0.4, 0.72)),
        (0.5, base),
        (0.6, m(12, 0.8, 0.6, 0.4, 0.4, 0.68)),
    ]
    assert choose_threshold(base, attempts)[0] == 0.6


def test_proposal_pool_ceiling_uses_maximum_one_to_one_matching_not_greedy():
    from scripts.analyze_proposal_verifier import maximum_matches

    assert maximum_matches([[0, 1], [0]]) == 2
    assert maximum_matches([[0], [0]]) == 1
    assert maximum_matches([[], []]) == 0
    assert maximum_matches([[0, 1], [1, 2], [0]]) == 3


def test_minimal_annotation_subset_preserves_bbox_area_crowd_and_excludes_images():
    from scripts.replay_proposal_verifier import annotations_subset

    data = {
        "images": [
            {"id": 1, "width": 100, "height": 100, "flickr_url": "not copied"},
            {"id": 2, "width": 20, "height": 20},
        ],
        "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
        "annotations": [
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [1, 1, 20, 20],
                "area": 200,
                "iscrowd": 1,
                "segmentation": [],
            }
        ],
    }
    out = annotations_subset(data, [1])
    assert out["images"] == [{"id": 1, "width": 100, "height": 100}]
    assert out["categories"] == [{"id": 1, "name": "person"}]
    assert out["annotations"] == [
        {
            "id": 2,
            "image_id": 1,
            "category_id": 1,
            "bbox": [1, 1, 20, 20],
            "area": 200,
            "iscrowd": 1,
        }
    ]
    with pytest.raises(ValueError, match="Missing"):
        annotations_subset(data, [999])


def test_size_oracle_ceilings_are_independent_and_not_additive(tmp_path):
    from scripts.analyze_proposal_verifier import proposal_ceiling

    cat = {name: i + 1 for i, name in enumerate(COCO_NAMES)}
    data = {
        "categories": [{"id": i, "name": name} for name, i in cat.items()],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": cat["person"],
                "bbox": [0, 0, 100, 100],
                "area": 100,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": cat["bicycle"],
                "bbox": [0, 0, 100, 100],
                "area": 10000,
                "iscrowd": 0,
            },
        ],
    }
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(data))
    records = [
        {
            "image_id": 1,
            "width": 200,
            "height": 200,
            "predictions": [detection("person", 0.8, [0, 0, 0.5, 0.5])],
        }
    ]
    result = proposal_ceiling(path, records)
    assert (
        result["gt"] == 2
        and result["geometric_matches"] == 1
        and result["class_aware_matches"] == 1
    )
    assert result["by_size"]["small"]["geometric_recall_ceiling"] == 1
    assert result["by_size"]["small"]["class_aware_recall_ceiling"] == 1
    assert result["by_size"]["large"]["geometric_recall_ceiling"] == 1
    assert result["by_size"]["large"]["class_aware_recall_ceiling"] == 0
    assert result["by_size"]["medium"]["gt"] == 0
