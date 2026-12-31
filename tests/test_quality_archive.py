import copy
from pathlib import Path

import pytest

from scripts.evaluate_quality import digest
from scripts.freeze_quality_selection import select_groups
from scripts.replay_quality_archive import build

ARCHIVE = Path(__file__).resolve().parents[1] / "docs" / "benchmarks"
ANNOTATION = ARCHIVE / "source-specialization-independent-coco-annotations.json"


def test_replay_actual_archived_prediction_identity_and_event_counts():
    result = build(ARCHIVE)
    assert result["coco"]["sample_size"] == 20
    assert result["coco"]["closed_predictions_identical"] is True
    row = result["coco"]["runs"]["candidate"]["fixed_score_0.5"]["all"]
    assert row["f1"] == pytest.approx(192 / 276)
    assert row["false_discovery_rate"] == pytest.approx(41 / 137)
    assert row["duplicate_rate"] is None
    assert result["events"]["runs"]["baseline"]["selected_matches"] == 8
    assert result["events"]["runs"]["candidate"]["selected_matches"] == 9
    assert result["events"]["runs"]["candidate"]["precision"] is None


def test_replay_official_exact_public_annotations():
    pytest.importorskip("pycocotools")
    assert digest(ANNOTATION) == "7017ad78f51506b8289b0ee0a44227668882629661496a36b7de64839f3faea6"
    result = build(ARCHIVE, ANNOTATION)
    scope = result["coco"]["runs"]["candidate"]
    assert scope["evaluation_status"].startswith("official evaluator rerun")
    assert scope["official_bbox_ap_ar_archived"]["AP"] == pytest.approx(0.5900786893920035)
    custom = scope["custom_duplicate_diagnostic"]["results_by_raw_score_threshold"]["0.5"]
    assert (custom["tp"], custom["fp"], custom["fn"], custom["duplicates"]) == (96, 41, 43, 1)


def catalog_entry(n, group=None, stratum="street"):
    return {
        "image_id": str(n),
        "group_id": group or str(n),
        "stratum": stratum,
        "sha256": f"{n:064x}",
        "file": f"{n}.jpg",
        "source": "synthetic fixture",
        "author": "fixture",
        "license": "fixture",
        "width": 100,
        "height": 100,
    }


def test_group_selection_deterministic_order_independent_and_prior_exclusion():
    entries = [
        catalog_entry(1, "a"),
        catalog_entry(2, "a"),
        catalog_entry(3, "b"),
        catalog_entry(4, "c"),
        catalog_entry(5, "d"),
    ]
    plan = {"street": {"development": 1, "test": 2}}
    history = [{"images": [dict(entries[0], group_id="old-group")]}]
    first = select_groups(entries, plan, 20270101, history)
    assert first == select_groups(entries[::-1], plan, 20270101, history)
    assert first["blocked_prior_groups"] == 1
    assert {i["group_id"] for i in first["images"]} == {"b", "c", "d"}
    assert first["allocations"]["street"]["test"] == {"groups": 2, "images": 2}
    with pytest.raises(ValueError, match="Insufficient"):
        select_groups(entries, {"street": {"test": 4}}, 20270101, history)


def test_group_selection_rejects_duplicate_and_cross_stratum_groups():
    a = catalog_entry(1, "a")
    b = catalog_entry(2, "a", "interior")
    with pytest.raises(ValueError, match="single primary stratum"):
        select_groups([a, b], {"street": {"test": 1}}, 1)
    b = copy.deepcopy(a)
    with pytest.raises(ValueError, match="Duplicate"):
        select_groups([a, b], {"street": {"test": 1}}, 1)
