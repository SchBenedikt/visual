import csv
import json

import pytest

from scripts.evaluate_official import (
    coco_eval,
    mapped_detections,
    open_images_export,
    sample_ids,
)


def test_seeded_selection_is_order_independent():
    images = [{"id": i} for i in range(10)]
    assert sample_ids(images, 5, 20270101) == sample_ids(images[::-1], 5, 20270101)
    with pytest.raises(ValueError):
        sample_ids(images, 11, 0)


def test_mapped_detections_preserves_unmapped_count_and_converts_xyxy():
    records = [
        {
            "image_id": 1,
            "predictions": [
                {
                    "kind": "object",
                    "category": "object.dog",
                    "box": [0.1, 0.2, 0.5, 0.6],
                    "score": 0.8,
                },
                {"kind": "object", "category": "object.unknown", "box": [0, 0, 1, 1], "score": 0.4},
                {"kind": "scene", "category": "object.dog", "box": None, "score": 0.9},
            ],
        }
    ]
    detections, unmapped = mapped_detections(
        records, {1: {"width": 100, "height": 200}}, {"object.dog": 18}
    )
    assert len(detections) == 1
    assert detections[0]["bbox"] == pytest.approx([10, 40, 40, 80])
    assert unmapped == {"object.unknown": 1}
    records[0]["predictions"][0]["box"][0] = float("nan")
    with pytest.raises(ValueError):
        mapped_detections(records, {1: {"width": 100, "height": 200}}, {"object.dog": 18})


def test_coco_official_crowd_does_not_count_as_false_positive(tmp_path):
    pytest.importorskip("pycocotools")
    annotation = tmp_path / "gt.json"
    annotation.write_text(
        json.dumps(
            {
                "info": {},
                "images": [{"id": 1, "width": 200, "height": 200}],
                "categories": [{"id": 1, "name": "person"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [0, 0, 20, 20],
                        "area": 400,
                        "iscrowd": 0,
                    },
                    {
                        "id": 2,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [100, 100, 100, 100],
                        "area": 10000,
                        "iscrowd": 1,
                    },
                ],
            }
        )
    )
    detections = [
        {"image_id": 1, "category_id": 1, "bbox": box, "score": score}
        for box, score in [
            ([0, 0, 20, 20], 0.9),
            ([110, 110, 20, 20], 0.8),
            ([150, 150, 20, 20], 0.7),
            ([30, 30, 20, 20], 0.6),
        ]
    ]
    result = coco_eval(annotation, detections, [1], 0.5)
    row = result["fixed_score"]["by_area"]["all"]
    assert row == {
        "tp": 1,
        "fp": 1,
        "fn": 0,
        "gt": 1,
        "ignored_detections": 2,
        "precision": 0.5,
        "recall": 1.0,
    }
    assert result["metrics"]["AP"] == pytest.approx(1.0)
    empty = coco_eval(annotation, [], [1], 0.5)
    assert empty["fixed_score"]["by_area"]["all"]["fn"] == 1


def test_open_images_export_uses_official_column_order(tmp_path):
    path = tmp_path / "predictions.csv"
    result = open_images_export(
        [
            {
                "image_id": "img",
                "predictions": [
                    {
                        "kind": "object",
                        "category": "object.dog",
                        "box": [0.1, 0.2, 0.3, 0.4],
                        "score": 0.7,
                    },
                    {"kind": "object", "category": "unknown", "box": [0, 0, 1, 1], "score": 0.2},
                ],
            }
        ],
        {"object.dog": "/m/0bt9lr"},
        path,
    )
    rows = list(csv.DictReader(path.open()))
    assert rows == [
        {
            "ImageID": "img",
            "LabelName": "/m/0bt9lr",
            "Score": "0.7",
            "XMin": "0.1",
            "XMax": "0.3",
            "YMin": "0.2",
            "YMax": "0.4",
        }
    ]
    assert result["exported"] == 1
    assert result["unmapped"] == {"unknown": 1}
    assert result["metrics"].startswith("Not measured")


def test_lvis_official_federation_ignores_unknown_class(tmp_path):
    pytest.importorskip("lvis")
    from scripts.evaluate_official import lvis_eval

    annotation = tmp_path / "lvis.json"
    data = {
        "images": [
            {
                "id": 1,
                "width": 100,
                "height": 100,
                "neg_category_ids": [],
                "not_exhaustive_category_ids": [],
            },
            {
                "id": 2,
                "width": 100,
                "height": 100,
                "neg_category_ids": [],
                "not_exhaustive_category_ids": [],
            },
        ],
        "categories": [{"id": 1, "name": "person", "frequency": "f"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "area": 400}
        ],
    }
    detection = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "score": 0.8},
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 20, 20], "score": 0.9},
    ]
    annotation.write_text(json.dumps(data))
    unknown = lvis_eval(annotation, [dict(p) for p in detection], [1, 2])
    assert unknown["metrics"]["AP"] == pytest.approx(1.0)
    data["images"][1]["neg_category_ids"] = [1]
    annotation.write_text(json.dumps(data))
    negative = lvis_eval(annotation, [dict(p) for p in detection], [1, 2])
    assert negative["metrics"]["AP"] == pytest.approx(0.5)


def test_supported_only_preserves_raw_records_and_scores():
    from scripts.evaluate_official import evidence_records

    records = [
        {
            "image_id": 1,
            "predictions": [
                {"evidence_level": "crop_supported", "score": 0.41},
                {"evidence_level": "cross_detector", "score": 0.33},
                {"evidence_level": "candidate", "score": 0.99},
                {"evidence_level": "contradicted", "score": 0.98},
                {"evidence_level": "not_assessed", "score": 0.90},
            ],
        }
    ]
    selected = evidence_records(records)
    assert [row["score"] for row in selected[0]["predictions"]] == [0.41, 0.33]
    assert len(records[0]["predictions"]) == 5
    with pytest.raises(ValueError):
        evidence_records([{"image_id": 1, "predictions": [{"score": 0.99}]}])


def test_official_mask_evaluation_requires_actual_original_masks(tmp_path):
    pytest.importorskip("pycocotools")
    from scripts.evaluate_official import mapped_mask_detections

    annotation = tmp_path / "coco-mask.json"
    annotation.write_text(
        json.dumps(
            {
                "info": {},
                "images": [{"id": 1, "width": 4, "height": 4}],
                "categories": [{"id": 1, "name": "cat"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [0, 0, 2, 2],
                        "area": 4,
                        "iscrowd": 0,
                        "segmentation": [[0, 0, 2, 0, 2, 2, 0, 2]],
                    }
                ],
            }
        )
    )
    p = {
        "kind": "object",
        "category": "object.cat",
        "box": [0, 0, 0.5, 0.5],
        "score": 0.9,
        "mask": {"source": "original_image", "width": 4, "height": 4, "counts": [0, 2, 2, 2, 10]},
    }
    missing = dict(p)
    del missing["mask"]
    records = [{"image_id": 1, "predictions": [p, missing]}]
    rows, unmapped, missing_count = mapped_mask_detections(
        records, {1: {"width": 4, "height": 4}}, {"object.cat": 1}
    )
    assert missing_count == 1 and unmapped == {}
    assert len(rows) == 1 and "bbox" not in rows[0]
    assert coco_eval(annotation, rows, [1], 0.5, "segm")["metrics"]["AP"] == pytest.approx(1)
    p["mask"]["source"] = "retained_preview"
    with pytest.raises(ValueError, match="not previews"):
        mapped_mask_detections(records, {1: {"width": 4, "height": 4}}, {"object.cat": 1})
    with pytest.raises(ValueError, match="not measured"):
        mapped_mask_detections(
            [{"image_id": 1, "predictions": [missing]}],
            {1: {"width": 4, "height": 4}},
            {"object.cat": 1},
        )


def test_official_lvis_mask_with_federated_scope(tmp_path):
    pytest.importorskip("lvis")
    pytest.importorskip("pycocotools")
    from scripts.evaluate_official import lvis_eval, mapped_mask_detections

    annotation = tmp_path / "lvis-mask.json"
    annotation.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "width": 4,
                        "height": 4,
                        "neg_category_ids": [],
                        "not_exhaustive_category_ids": [],
                    },
                    {
                        "id": 2,
                        "width": 4,
                        "height": 4,
                        "neg_category_ids": [],
                        "not_exhaustive_category_ids": [],
                    },
                ],
                "categories": [{"id": 1, "name": "cat", "frequency": "r"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [0, 0, 2, 2],
                        "area": 4,
                        "segmentation": [[0, 0, 2, 0, 2, 2, 0, 2]],
                    }
                ],
            }
        )
    )
    p = {
        "kind": "object",
        "category": "object.cat",
        "box": [0, 0, 0.5, 0.5],
        "score": 0.8,
        "mask": {"source": "original_image", "width": 4, "height": 4, "counts": [0, 2, 2, 2, 10]},
    }
    rows, _, _ = mapped_mask_detections(
        [{"image_id": 1, "predictions": [p]}, {"image_id": 2, "predictions": [dict(p, score=0.9)]}],
        {1: {"width": 4, "height": 4}, 2: {"width": 4, "height": 4}},
        {"object.cat": 1},
    )
    result = lvis_eval(annotation, rows, [1, 2], "segm")
    assert result["metrics"]["AP"] == pytest.approx(1.0)
    # A rectangle presented without a mask is never accepted as segmentation.
    with pytest.raises(ValueError, match="cannot substitute"):
        lvis_eval(
            annotation,
            [{"image_id": 1, "category_id": 1, "score": 0.9, "bbox": [0, 0, 2, 2]}],
            [1, 2],
            "segm",
        )
