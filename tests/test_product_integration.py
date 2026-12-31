"""Integration contracts for private exports, multi-upload and measured report cards."""

import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from scripts.summarize_product_benchmarks import summarize
from visual_core.export import recognition_csv
from visual_web.upload import prepare_uploads, submit_uploads
from visual_web.visualization import inline_download, inline_zoom_image


class Upload(io.BytesIO):
    def __init__(self, value, name):
        super().__init__(value)
        self.name = name
        self.size = len(value)
        self.type = "image/png"


def test_bounded_upload_dedup_and_legacy_id():
    cfg = {"ocr": True, "profile": "automatic"}
    entries, errors = prepare_uploads(
        [
            Upload(b"same", "a.png"),
            Upload(b"same", "dup.png"),
            Upload(b"thrice", "b.png"),
            Upload(b"", "empty.png"),
            Upload(b"x" * 11, "large.png"),
        ],
        cfg,
        max_batch=5,
        max_upload_bytes=10,
    )
    expected = (
        "web-"
        + hashlib.sha256(b"same").hexdigest()[:32]
        + "-"
        + hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    )
    assert entries[0][1] == expected
    assert [row[0] for row in entries] == [1, 3]
    assert errors == [
        {"item": 2, "error": "duplicate_input"},
        {"item": 4, "error": "empty_or_too_large"},
        {"item": 5, "error": "empty_or_too_large"},
    ]
    assert all(f.tell() == 0 for _, _, f in entries)
    with pytest.raises(ValueError):
        prepare_uploads([Upload(b"a", "a.png")] * 2, cfg, max_batch=1, max_upload_bytes=10)


def test_batch_client_preserves_partial_errors_and_missing_results():
    class FakeAPI:
        def post(self, path, **kwargs):
            assert path == "analyze/batch"
            ids = json.loads(kwargs["data"]["ids"])
            assert len(ids) == len(kwargs["files"]) == 3
            assert all(field == "files" for field, _ in kwargs["files"])
            return {
                "results": [
                    {"media_id": ids[1], "error": "queue_full"},
                    {"media_id": ids[0], "state": "queued", "job_id": "job"},
                ]
            }

    entries, _ = prepare_uploads(
        [Upload(str(i).encode(), f"{i}.png") for i in range(3)],
        {},
        max_batch=3,
        max_upload_bytes=10,
    )
    rows = submit_uploads(FakeAPI(), entries, {})
    assert [r["item"] for r in rows] == [1, 2, 3]
    assert rows[0]["job_id"] == "job"
    assert rows[1]["error"] == "queue_full"
    assert rows[2]["error"] == "missing_batch_result"


def test_single_upload_keeps_legacy_api_path():
    class FakeAPI:
        def post(self, path, **kwargs):
            assert path == "analyze"
            assert kwargs["files"]["file"][0] == "one.png"
            return {"state": "queued", "media_id": kwargs["data"]["media_id"]}

    entries, _ = prepare_uploads([Upload(b"a", "one.png")], {}, max_batch=1, max_upload_bytes=10)
    assert submit_uploads(FakeAPI(), entries, {})[0]["item"] == 1


def test_csv_exports_raw_ocr_and_escapes_spreadsheet_formulas():
    rows = list(
        csv.DictReader(
            io.StringIO(
                recognition_csv(
                    {
                        "id": "test",
                        "predictions": [
                            {
                                "kind": "object",
                                "category": "object.sign",
                                "label": "=cmd()",
                                "box": [0.1, 0.2, 0.3, 0.4],
                                "score": 0.72,
                                "score_type": "owlv2_raw_score",
                                "evidence_level": "candidate",
                                "timestamp": 1.5,
                            },
                            {
                                "kind": "scene",
                                "category": "scene.indoor",
                                "box": None,
                                "score": 0.82,
                            },
                        ],
                        "ocr": [
                            {
                                "timestamp": 1.5,
                                "words": [
                                    {"text": "  +formula", "box": [0, 0, 1, 1], "confidence": 0.61}
                                ],
                            },
                            {"text": "@legacy"},
                        ],
                    }
                ).decode("utf-8")
            )
        )
    )
    assert rows[0]["label"] == "'=cmd()"
    assert rows[0]["raw_model_score"] == "0.72"
    assert rows[0]["x_max_normalized"] == "0.3"
    assert rows[1]["x_min_normalized"] == ""
    assert rows[2]["row_type"] == "ocr"
    assert rows[2]["ocr_text"] == "'  +formula"
    assert rows[2]["ocr_raw_confidence"] == "0.61"
    assert rows[3]["ocr_text"] == "'@legacy"
    assert rows[3]["x_min_normalized"] == ""
    assert "confidence" not in rows[0]


def test_private_download_and_zoom_are_escaped_inline():
    html = inline_download(b"abc", 'a"><script>', "text/csv", "<Click>")
    assert "<script>" not in html and "&lt;Click&gt;" in html
    assert "data:text/csv;base64,YWJj" in html
    zoom = inline_zoom_image(b"abc", '"><script>', 200)
    assert "<script>" not in zoom and "width:200%" in zoom
    with pytest.raises(ValueError):
        inline_download(b"x", "x", "text/html", "unsafe")
    with pytest.raises(ValueError):
        inline_zoom_image(b"x", "test", 10000)


def test_measured_cards_are_exactly_regenerated_from_actual_archives():
    source = Path("docs/benchmarks")
    report = summarize(source)
    assert report == json.loads(Path("visual_web/reports/product-benchmarks.json").read_text())
    assert report["closed"]["image_count"] == 20
    fixed = report["closed"]["candidate"]["fixed_score"]["by_area"]["all"]
    assert fixed["tp"] == 96 and fixed["fp"] == 41 and fixed["fn"] == 43
    assert fixed["f1"] == pytest.approx(192 / 276)
    assert fixed["false_discovery_rate"] == pytest.approx(41 / 137)
    assert (
        report["visibility"]["results"]["new_supported_and_strong"]["fixed_all_emitted"]["tp"] == 85
    )


def test_actual_report_and_ocr_frontend_widgets():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string("""
from pathlib import Path
from visual_web.benchmark_ui import measured_benchmark_cards
from visual_web.app import ocr_results
measured_benchmark_cards(Path("visual_web/reports/product-benchmarks.json"))
ocr_results({"ocr": [{"text": "<script>unsafe</script>", "timestamp": 2.0,
                      "words": [{"text": "sign", "confidence": .5}]}]})
""").run()
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Precision"] == "70.1%"
    assert values["Recall"] == "69.1%"
    assert values["Candidate selected matches"] == "9/12"
    assert any("Development goals" in i.value for i in at.info)
    assert any(x.value == "<script>unsafe</script>" for x in at.text)


def test_cuda_override_does_not_weaken_base_container_security():
    yaml = pytest.importorskip("yaml")
    overlay = yaml.safe_load(Path("docker-compose.cuda.yml").read_text())["services"]
    assert overlay["visual"]["gpus"] == "all"
    assert overlay["visual"]["environment"]["VISUAL_DEVICE"] == "cuda"
    for service in overlay.values():
        assert set(service) <= {"build", "image", "environment", "gpus"}
        assert service["build"]["dockerfile"] == "Dockerfile.cuda"
    for file in ("docker-compose.yml", "docker-compose.web.yml"):
        base = yaml.safe_load(Path(file).read_text())["services"]["visual"]
        assert base["read_only"]
        assert base["cap_drop"] == ["ALL"]
        assert "no-new-privileges:true" in base["security_opt"]
    assert "VISUAL_TOKENS_JSON={}" in Path(".env.example").read_text()
    workflow = yaml.safe_load(Path(".github/workflows/cuda-build.yml").read_text())
    # No image publishing is added to this explicitly dispatched build.
    assert workflow["permissions"] == {"contents": "read"}
    assert "docker push" not in Path(".github/workflows/cuda-build.yml").read_text()


def test_aggregate_upload_and_inline_download_bounds(monkeypatch):
    from visual_web import upload, visualization

    monkeypatch.setattr(upload, "MAX_BATCH_BYTES", 4)
    with pytest.raises(ValueError, match="frontend"):
        upload.prepare_uploads(
            [Upload(b"abc", "a.png"), Upload(b"def", "b.png")],
            {},
            max_batch=2,
            max_upload_bytes=10,
        )
    monkeypatch.setattr(visualization, "MAX_INLINE_EXPORT_BYTES", 4)
    with pytest.raises(ValueError, match="size"):
        visualization.inline_download(b"abcde", "x.csv", "text/csv", "Download")
