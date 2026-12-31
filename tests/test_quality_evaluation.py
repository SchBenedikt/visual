import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.evaluate_quality import evaluate, mask_iou, validate_manifest

MANIFEST_HASH = "a" * 64


def image(key, annotations, split="test", group=None):
    return {
        "image_id": key,
        "group_id": group or key,
        "sha256": hashlib.sha256(key.encode()).hexdigest(),
        "split": split,
        "width": 100,
        "height": 100,
        "source": "synthetic numerical fixture, not benchmark evidence",
        "author": "fixture",
        "license": "test fixture",
        "annotations": annotations,
    }


def target(id_, category, box, **extra):
    return {"id": id_, "category": category, "box": box, **extra}


def detection(category, box, score=0.9, **extra):
    return {"category": category, "box": box, "score": score, **extra}


def manifest(images, scope="exhaustive"):
    return {
        "schema": "visual-quality-v1",
        "dataset": "synthetic numerical fixture; not a measured model",
        "scope": scope,
        "taxonomy_version": "fixture",
        "annotation_protocol": "exhaustive fixture boxes",
        "taxonomy": {"cat": "cat", "dog": "dog", "kitty": "cat"},
        "unmapped_policy": "unscored",
        "operating_point": {
            "score_threshold": 0.5,
            "statuses": None,
            "score_type": "raw_rank_score",
        },
        "images": images,
    }


def run(m, rows, split="test", digest=MANIFEST_HASH):
    return {
        "schema": "visual-quality-v1",
        "run_id": "synthetic fixture",
        "complete": True,
        "manifest_sha256": digest,
        "split": split,
        "engine_sha256": "b" * 64,
        "pipeline_sha256": "c" * 64,
        "model_manifests": {"fixture": "d" * 64},
        "records": [
            {
                "image_id": i["image_id"],
                "image_sha256": i["sha256"],
                "predictions": rows.get(i["image_id"], []),
            }
            for i in m["images"]
            if i["split"] == split
        ],
    }


def test_one_to_one_errors_unmapped_scope_and_occlusion():
    small = [0, 0, 0.2, 0.2]
    medium = [0.3, 0.3, 0.8, 0.8]
    m = manifest(
        [
            image(
                "a",
                [
                    target("a1", "cat", small, occlusion="partial"),
                    target("a2", "dog", medium, occlusion="unknown"),
                ],
            ),
            image("b", [target("b1", "cat", [0, 0, 1, 1], occlusion="heavy")]),
            image("c", [target("c1", "dog", [0, 0, 1, 1], ignore=True)]),
        ]
    )
    r = run(
        m,
        {
            "a": [
                detection("kitty", small, 0.99),
                detection("cat", small, 0.8),
                detection("cat", medium, 0.7),
                detection("dog", [0.3, 0.3, 0.4, 0.4], 0.6),
                detection("unmapped", [0, 0, 0.1, 0.1], 0.59),
            ],
            "c": [detection("dog", [0, 0, 1, 1]), detection("dog", [0, 0, 1, 1], 0.8)],
        },
    )
    report = evaluate(m, r, MANIFEST_HASH, "test")
    assert report["fixed"] == pytest.approx(
        {
            "tp": 1,
            "fp": 3,
            "fn": 2,
            "precision": 0.25,
            "recall": 1 / 3,
            "f1": 2 / 7,
            "false_discovery_rate": 0.75,
            "duplicates": 1,
            "duplicate_rate": 0.25,
        }
    )
    assert report["error_counts"] == {"duplicate": 1, "wrong_label": 1, "localization": 1}
    assert report["unmapped_prediction_counts"] == {"unmapped": 1}
    assert report["target_recall_by_group"]["size:small"]["recall"] == 1
    assert report["target_recall_by_group"]["occlusion:occluded"]["recall"] == 0.5
    assert report["target_recall_by_group"]["occlusion:unknown"]["recall"] == 0
    assert report["false_positives_per_image"] == 1
    assert report["by_image"]["c"]["ignored_predictions"] == 2
    assert len(report["error_examples"]) == 3
    assert len(report["miss_examples"]) == 2
    assert report["box_ap"]["by_size"]["small"]["AP50"] == 1


def test_ap_ranking_and_ar_do_not_use_operating_cutoff():
    m = manifest([image("a", [target("1", "cat", [0, 0, 0.5, 0.5])])])
    r = run(
        m,
        {
            "a": [
                detection("cat", [0.7, 0.7, 0.9, 0.9], 0.9),
                detection("cat", [0, 0, 0.5, 0.5], 0.4),
            ]
        },
    )
    out = evaluate(m, r, MANIFEST_HASH, "test")
    assert out["fixed"]["tp"] == 0
    assert out["fixed"]["fp"] == 1
    assert out["box_ap"]["AP50"] == 0.5
    assert out["box_ap"]["AP50_95"] == 0.5
    assert out["box_ap"]["AR"]["1"] == 0
    assert out["box_ap"]["AR"]["10"] == 1
    assert out["excluded_predictions"]["score"] == 1


def test_selected_targets_never_claim_precision_fdr_ap_or_calibration():
    m = manifest([image("a", [target("1", "cat", [0, 0, 1, 1])])], scope="selected")
    r = run(m, {"a": [detection("cat", [0, 0, 1, 1]), detection("dog", [0, 0, 0.5, 0.5])]})
    out = evaluate(m, r, MANIFEST_HASH, "test")
    assert out["fixed"]["recall"] == 1
    for k in ("precision", "f1", "false_discovery_rate", "duplicate_rate"):
        assert out["fixed"][k] is None
    assert out["box_ap"] is None
    assert out["mask_ap"] is None
    assert out["error_counts"] is None
    assert out["by_image"]["a"]["errors"] is None
    assert out["calibration"]["ece"] is None
    m["unmapped_policy"] = "false_positive"
    with pytest.raises(ValueError, match="Selected targets"):
        evaluate(m, r, MANIFEST_HASH, "test")


def test_exhaustive_open_scope_counts_unmapped_only_when_frozen_explicitly():
    m = manifest([image("a", [target("1", "cat", [0, 0, 1, 1])])])
    m["unmapped_policy"] = "false_positive"
    out = evaluate(
        m,
        run(m, {"a": [detection("cat", [0, 0, 1, 1]), detection("foo", [0, 0, 0.3, 0.3])]}),
        MANIFEST_HASH,
        "test",
    )
    assert out["fixed"]["tp"] == 1 and out["fixed"]["fp"] == 1


def test_visibility_policy_does_not_hide_unscored_counts():
    m = manifest([image("a", [target("1", "cat", [0, 0, 0.3, 0.3])])])
    m["operating_point"]["statuses"] = ["supported"]
    r = run(
        m,
        {
            "a": [
                detection("cat", [0, 0, 0.3, 0.3], status="candidate"),
                detection("dog", [0.7, 0.7, 1, 1], status="supported"),
            ]
        },
    )
    out = evaluate(m, r, MANIFEST_HASH, "test")
    assert out["fixed"]["tp"] == 0 and out["fixed"]["fn"] == 1
    assert out["excluded_predictions"]["status"] == 1


def test_empty_predictions_no_invented_precision_and_null_unavailable_metrics():
    m = manifest([image("a", [target("1", "cat", [0, 0, 1, 1])])])
    out = evaluate(m, run(m, {}), MANIFEST_HASH, "test")
    assert out["fixed"]["precision"] is None
    assert out["fixed"]["recall"] == 0
    assert out["fixed"]["f1"] == 0
    assert out["box_ap"]["AP50"] == 0
    assert out["calibration"]["ece"] is None
    assert out["mask_ap"] is None
    assert out["timing"]["seconds"]["median"] is None


def test_low_iou_does_not_count_and_unknown_category_never_matches():
    m = manifest([image("a", [target("1", "cat", [0, 0, 1, 1])])])
    out = evaluate(
        m,
        run(m, {"a": [detection("cat", [0, 0, 0.4, 0.4]), detection("kitty", [0, 0, 0.5, 0.5])]}),
        MANIFEST_HASH,
        "test",
    )
    assert out["fixed"]["tp"] == 0
    assert out["error_counts"] == {"localization": 2}


def test_mask_ap_uses_real_masks_and_missing_mask_is_not_fabricated():
    a = {"width": 2, "height": 2, "counts": [0, 1, 3]}
    b = {"width": 2, "height": 2, "counts": [1, 1, 2]}
    assert mask_iou(a, b) == 0
    assert mask_iou(a, a) == 1
    im = image("a", [target("1", "cat", [0, 0, 1, 1], mask=a)])
    im["mask_size"] = [2, 2]
    m = manifest([im])
    d = detection("cat", [0, 0, 1, 1], mask=a)
    out = evaluate(m, run(m, {"a": [d]}), MANIFEST_HASH, "test")
    assert out["mask_ap"]["AP50_95"] == 1
    d["mask"] = b
    out = evaluate(m, run(m, {"a": [d]}), MANIFEST_HASH, "test")
    assert out["box_ap"]["AP50"] == 1 and out["mask_ap"]["AP50"] == 0
    del d["mask"]
    out = evaluate(m, run(m, {"a": [d]}), MANIFEST_HASH, "test")
    assert out["mask_ap"]["AP50"] == 0 and out["mask_coverage"]["prediction_masks"] == 0
    d["mask"] = {"width": 2, "height": 2, "counts": [1, 4]}
    with pytest.raises(ValueError, match="RLE"):
        evaluate(m, run(m, {"a": [d]}), MANIFEST_HASH, "test")


def test_calibration_only_disjoint_declared_fit_and_complete_probabilities():
    m = manifest(
        [image("cal", [], split="calibration"), image("a", [target("1", "cat", [0, 0, 1, 1])])]
    )
    r = run(
        m,
        {
            "a": [
                detection("cat", [0, 0, 1, 1], probability=0.8),
                detection("dog", [0, 0, 1, 1], probability=0.3),
            ]
        },
    )
    assert evaluate(m, r, MANIFEST_HASH, "test")["calibration"]["ece"] is None
    r["calibration"] = {
        "method": "fixture isotonic",
        "fit_split": "calibration",
        "fit_manifest_sha256": MANIFEST_HASH,
        "fit_image_sha256": [m["images"][0]["sha256"]],
        "artifact_sha256": "e" * 64,
    }
    out = evaluate(m, r, MANIFEST_HASH, "test")
    assert out["calibration"]["ece"] == pytest.approx(0.25)
    assert out["calibration"]["brier"] == pytest.approx(0.065)
    del r["records"][0]["predictions"][0]["probability"]
    assert evaluate(m, r, MANIFEST_HASH, "test")["calibration"]["ece"] is None
    r["calibration"]["fit_image_sha256"] = [m["images"][1]["sha256"]]
    with pytest.raises(ValueError, match="Calibration provenance"):
        evaluate(m, r, MANIFEST_HASH, "test")


def test_split_leakage_across_identical_content_group_and_history():
    a = image("a", [], split="development", group="burst1")
    b = image("b", [], group="burst1")
    m = manifest([a, b])
    with pytest.raises(ValueError, match="Group leaks"):
        validate_manifest(m)
    b["group_id"] = "burst2"
    b["sha256"] = a["sha256"]
    with pytest.raises(ValueError, match="duplicate image bytes"):
        validate_manifest(m)
    b["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="Test leakage"):
        validate_manifest(m, [{"images": [dict(b, image_id="different")]}])
    with pytest.raises(ValueError, match="Test leakage"):
        validate_manifest(m, [{"images": [dict(b, sha256="e" * 64, image_id="different")]}])


@pytest.mark.parametrize(
    "bad", ["missing", "duplicate", "hash", "geometry", "nan", "partial", "model"]
)
def test_invalid_run_rejected(bad):
    m = manifest([image("a", []), image("b", [])])
    r = run(m, {"a": [detection("cat", [0, 0, 1, 1])]})
    if bad == "missing":
        r["records"].pop()
    elif bad == "duplicate":
        r["records"].append(copy.deepcopy(r["records"][0]))
    elif bad == "hash":
        r["records"][0]["image_sha256"] = "x"
    elif bad == "geometry":
        r["records"][0]["predictions"][0]["box"] = [0, 0, 0, 1]
    elif bad == "nan":
        r["records"][0]["predictions"][0]["score"] = float("nan")
    elif bad == "partial":
        r["complete"] = False
    elif bad == "model":
        r["model_manifests"] = {}
    with pytest.raises(ValueError):
        evaluate(m, r, MANIFEST_HASH, "test")


def test_resource_measurements_missing_not_zero():
    m = manifest([image("a", []), image("b", [])])
    r = run(m, {})
    r["records"][0].update(seconds=2, rss_bytes=100, vram_bytes=None)
    out = evaluate(m, r, MANIFEST_HASH, "test")
    assert out["timing"]["seconds"] == {
        "measured_images": 1,
        "total_images": 2,
        "median": 2,
        "p95": 2,
        "max": 2,
    }
    assert out["timing"]["vram_bytes"]["max"] is None


def test_cli_validates_manifest_bytes_and_writes_json(tmp_path):
    m = manifest([image("a", [target("1", "cat", [0, 0, 1, 1])])])
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(m))
    hash_ = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    outputs = tmp_path / "predictions.json"
    outputs.write_text(json.dumps(run(m, {"a": [detection("cat", [0, 0, 1, 1])]}, digest=hash_)))
    report = tmp_path / "report.json"
    call = [
        sys.executable,
        "-m",
        "scripts.evaluate_quality",
        "--manifest",
        str(manifest_path),
        "--predictions",
        str(outputs),
        "--split",
        "test",
        "--output",
        str(report),
    ]
    subprocess.run(call, check=True, cwd=Path(__file__).resolve().parents[1], capture_output=True)
    data = json.loads(report.read_text())
    assert data["fixed"]["precision"] == 1
    assert data["input_sha256"]["predictions"] == hashlib.sha256(outputs.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(m) + "\n")
    bad = subprocess.run(call, cwd=Path(__file__).resolve().parents[1], capture_output=True)
    assert bad.returncode != 0
    assert b"Manifest bytes mismatch" in bad.stderr


def test_raw_vs_visible_and_group_bootstrap_report():
    m = manifest(
        [
            image("a", [target("1", "cat", [0, 0, 0.2, 0.2], occlusion="partial")]),
            image("b", [target("2", "dog", [0, 0, 1, 1], occlusion="none")]),
        ]
    )
    m["operating_point"]["statuses"] = ["supported"]
    r = run(
        m,
        {
            "a": [detection("cat", [0, 0, 0.2, 0.2], status="candidate")],
            "b": [detection("dog", [0, 0, 1, 1], status="supported")],
        },
    )
    out = evaluate(m, r, MANIFEST_HASH, "test")
    assert out["fixed"]["recall"] == 0.5
    assert out["all_emitted_diagnostic"]["recall"] == 1
    assert out["emitted_status_counts"] == {"candidate": 1, "supported": 1}
    assert out["fixed_by_category"]["cat"]["fn"] == 1
    assert out["fixed_by_category"]["dog"]["precision"] == 1
    assert out["group_bootstrap_95"]["groups"] == 2
    assert out["goal_assessment"]["goals"]["recall"]["met"] is False
    assert out["goal_assessment"]["all_targets_met_on_this_split"] is False


def test_goal_report_only_measured_and_never_selected():
    m = manifest([image("a", [target("1", "cat", [0, 0, 0.2, 0.2], occlusion="partial")])])
    r = run(m, {"a": [detection("cat", [0, 0, 0.2, 0.2])]})
    out = evaluate(m, r, MANIFEST_HASH, "test")
    assert out["goal_assessment"]["all_targets_met_on_this_split"] is True
    assert out["goal_assessment"]["goals"]["occluded_object_recall"]["value"] == 1
    m["scope"] = "selected"
    out = evaluate(m, r, MANIFEST_HASH, "test")
    assert out["goal_assessment"]["all_targets_met_on_this_split"] is False
    assert out["goal_assessment"]["goals"]["recall"]["met"] is None


def test_optional_image_bytes_check_blocks_path_escape_and_corrupt_file(tmp_path):
    from scripts.evaluate_quality import verify_image_bytes

    data = b"fixture-original"
    file = tmp_path / "a.bin"
    file.write_bytes(data)
    im = image("a", [])
    im["file"] = "a.bin"
    im["sha256"] = hashlib.sha256(data).hexdigest()
    m = manifest([im])
    assert verify_image_bytes(m, tmp_path, "test") == 1
    file.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="does not match"):
        verify_image_bytes(m, tmp_path, "test")
    im["file"] = "../outside.bin"
    with pytest.raises(ValueError, match="escapes root"):
        verify_image_bytes(m, tmp_path, "test")
