import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visual_core.config import Settings
from visual_core.engine import Engine, Options


@pytest.mark.inference
def test_local_real_inference():
    if not os.getenv("VISUAL_TEST_MODELS"):
        pytest.skip("Set VISUAL_TEST_MODELS to verified model directory")
    s = Settings(
        models=Path(os.environ["VISUAL_TEST_MODELS"]), tokens={"test": "x" * 32}, device="cpu"
    )
    engine = Engine(s)
    r, v, _ = engine.analyze_image(Image.new("RGB", (320, 240), "white"), Options())
    assert v.shape == (768,) and np.isclose(np.linalg.norm(v), 1)
    assert np.isfinite(v).all()
    query = engine.text_embedding("Ein Hund")
    assert query.shape == v.shape and np.isclose(np.linalg.norm(query), 1)
    expected = {"detector", "semantic"}
    if engine.extended_model_present():
        expected.add("open_vocabulary")
    if engine.model_present("generative"):
        expected.add("generative")
    if engine.extended_model_present() and engine.model_present("open_vocabulary_owl"):
        expected.add("open_vocabulary_owl")
    assert set(engine.models) == expected
    assert all(0 <= p["score"] <= 1 for p in r)


@pytest.mark.inference
def test_actual_api_inference_and_search(tmp_path):
    model_dir = os.getenv("VISUAL_TEST_MODELS")
    photo = os.getenv("VISUAL_TEST_IMAGE")
    if not model_dir or not photo:
        pytest.skip("Set verified models and a non-private sample image")
    import time

    from fastapi.testclient import TestClient

    from visual_service.http_api import create_app

    s = Settings(
        data=tmp_path,
        models=Path(model_dir),
        tokens={"alice": "A" * 32, "bob": "B" * 32},
        device="cpu",
    )
    headers = {"Authorization": "Bearer " + "A" * 32}
    with TestClient(create_app(s)) as c:
        with open(photo, "rb") as f:
            response = c.post(
                "/api/v1/analyze",
                headers=headers,
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"media_id": "sample", "configuration": '{"retain_preview":true}'},
            )
        assert response.status_code == 202, response.text
        id = response.json()["job_id"]
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            job = c.get("/api/v1/jobs/" + id, headers=headers).json()
            if job["state"] in ("done", "failed"):
                break
            time.sleep(0.25)
        assert job["state"] == "done", job
        media = c.get("/api/v1/media/sample", headers=headers).json()
        assert media["embedding_version"] and media["predictions"]
        if (
            Path(model_dir) / "owlv2-base-patch16-ensemble" / "visual-manifest.json"
        ).is_file() and (
            Path(model_dir) / "grounding-dino-tiny" / "visual-manifest.json"
        ).is_file():
            specialized = media["analysis"]["frames"][0]["source_specialization"]
            assert specialized["status"] == "applied" and not specialized["novel_closed_enabled"]
            assert specialized["closed_baseline_count"] > 0
        intelligence = c.get("/api/v1/media/sample/object-intelligence", headers=headers).json()
        assert intelligence["objects"] and intelligence["relations"]
        selected = next(o for o in intelligence["objects"] if o["has_embedding"])
        if (Path(model_dir) / "sam2.1-hiera-tiny" / "visual-manifest.json").is_file():
            from visual_core.object_intelligence import decode_mask

            seg = c.post(
                f"/api/v1/media/sample/segments/{selected['seq']}",
                headers=headers,
                json={"generation": intelligence["generation"]},
            )
            assert seg.status_code == 200, seg.text
            assert decode_mask(seg.json()["mask"]).any()
        with open(photo, "rb") as f:
            copy = c.post(
                "/api/v1/analyze",
                headers=headers,
                files={"file": ("test.jpg", f, "image/jpeg")},
                data={"media_id": "duplicate", "configuration": '{"retain_preview":true}'},
            )
        assert copy.json()["reused"]
        similar = c.post(
            "/api/v1/search/objects",
            headers=headers,
            json={
                "media_id": "sample",
                "seq": selected["seq"],
                "generation": intelligence["generation"],
                "category_only": True,
            },
        )
        assert similar.status_code == 200 and similar.json()["results"][0]["id"] == "duplicate"
        assert similar.json()["results"][0]["score"] > 0.999
        assert job["progress"]["stage"] == "done"
        assert job["progress"]["frames_completed"] == 1
        assert (
            job["progress"]["detector_passes_completed"]
            == media["analysis"]["frames"][0]["detector_passes"]
        )
        assert any(
            p["kind"] == "object" and p["model"].startswith("PekingU") for p in media["predictions"]
        )
        assert c.post("/api/v1/search", headers=headers, json={"text": "photo"}).json()["results"][
            0
        ]["id"] in {"sample", "duplicate"}
        assert (
            c.post(
                "/api/v1/search",
                headers={"Authorization": "Bearer " + "B" * 32},
                json={"text": "photo"},
            ).json()["results"]
            == []
        )


@pytest.mark.inference
def test_actual_ephemeral_live_recognition(tmp_path):
    model_dir = os.getenv("VISUAL_TEST_MODELS")
    photo = os.getenv("VISUAL_TEST_IMAGE")
    if not model_dir or not photo:
        pytest.skip("Set verified models and a non-private sample image")
    from fastapi.testclient import TestClient

    from visual_service.http_api import create_app

    s = Settings(data=tmp_path, models=Path(model_dir), tokens={"alice": "A" * 32}, device="cpu")
    headers = {"Authorization": "Bearer " + "A" * 32}
    with TestClient(create_app(s)) as c:
        before = c.get("/api/v1/stats", headers=headers).json()
        with open(photo, "rb") as f:
            res = c.post(
                "/api/v1/live/recognize",
                headers=headers,
                files={"file": ("camera.jpg", f, "image/jpeg")},
            )
        assert res.status_code == 200, res.text
        result = res.json()
        assert result["retained"] is False and result["quality_mode"] == "automatic"
        assert result["elapsed_seconds"] > 0
        assert any(p.get("box") for p in result["predictions"])
        assert c.get("/api/v1/stats", headers=headers).json() == before
        assert not list((tmp_path / "spool").glob("*.upload"))
