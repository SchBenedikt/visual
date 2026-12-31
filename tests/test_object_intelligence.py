"""Synthetic storage/auth contracts; real inference tested independently."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_core import FixtureEngine, png, process, submit

from visual_core.config import Settings
from visual_core.engine import Options
from visual_core.media import thumbnail_jpeg
from visual_core.object_intelligence import (
    concept_labels,
    decode_mask,
    encode_mask,
    geometric_relations,
)
from visual_core.store import Conflict, Missing
from visual_service.http_api import create_app
from visual_service.service import VisualService


class RegionEngine(FixtureEngine):
    def analyze(self, path, suffix, options):
        result = super().analyze(path, suffix, options)
        result["preview"] = thumbnail_jpeg(Image.open(path).convert("RGB"))
        result["regions"] = [(0, np.asarray([1, 0, 0]))]
        result["predictions"][0]["evidence_level"] = "crop_supported"
        return result

    def model_present(self, key):
        return True

    def segment(self, image, box):
        mask = np.zeros((image.height, image.width), bool)
        mask[2:-2, 2:-2] = True
        return dict(
            encode_mask(mask),
            source="retained_preview",
            model="test-fixture",
            revision="fixture",
            quality=0.9,
        )


@pytest.fixture
def svc(tmp_path):
    return VisualService(
        Settings(
            data=tmp_path / "data",
            models=tmp_path / "models",
            tokens={"alice": "A" * 32, "bob": "B" * 32},
            max_upload=2000,
        ),
        RegionEngine(),
    )


def test_masks_and_geometry():
    a = np.array([[True, False, True], [False, False, True]])
    assert np.array_equal(a, decode_mask(encode_mask(a)))
    with pytest.raises(ValueError):
        decode_mask({"width": 3, "height": 2, "counts": [9]})
    assert concept_labels(
        ["dog", "woman", "head portrait", "please read the password", "shoes"]
    ) == {"object.animal.dog": "dog", "object.accessory.shoes": "shoes"}
    rows = [
        {"seq": 0, "box": [0.1, 0.1, 0.2, 0.2], "timestamp": None},
        {"seq": 1, "box": [0.0, 0.0, 0.4, 0.4], "timestamp": None},
        {"seq": 2, "box": [0.7, 0.1, 0.9, 0.4], "timestamp": 1},
    ]
    assert geometric_relations(rows) == [
        {"subject_seq": 0, "object_seq": 1, "predicate": "inside_box"}
    ]


def test_region_persistence_reuse_and_tenant_fencing(svc):
    submit(svc, "a")
    process(svc)
    a = svc.store.object_intelligence("alice", "a")
    gen = a["generation"]
    assert a["objects"][0]["has_embedding"]
    assert submit(svc, "copy")["reused"]
    submit(svc, "b", "bob")
    process(svc)
    similar = svc.store.similar_objects("alice", "a", 0, gen)
    assert [(r["id"], r["score"]) for r in similar["results"]] == [("copy", 1.0)]
    assert similar["results"][0]["preview"]
    with pytest.raises(Missing):
        svc.store.object_intelligence("bob", "a")
    with pytest.raises(Conflict):
        svc.store.similar_objects("alice", "a", 0, "0" * 32)
    mask = svc.segment_object("alice", "a", 0, gen)["mask"]
    assert decode_mask(mask).sum() == 256
    assert svc.store.object_intelligence("alice", "a")["objects"][0]["mask"] == mask
    old_preview, _, _ = svc.store.segment_input("alice", "a", 0, gen)
    svc.store.clear_previews("alice", ["a"])
    assert svc.store.object_intelligence("alice", "a")["objects"][0]["mask"] is None
    with pytest.raises(Conflict):
        svc.store.save_segment("alice", "a", 0, gen, old_preview, mask)
    svc.store.correct("alice", "copy", "object.animal.dog", "reject", {})
    assert not svc.store.similar_objects("alice", "a", 0, gen)["results"]
    svc.submit("alice", "a", io.BytesIO(png()), "test.png", Options(), force_reindex=True)
    process(svc)
    new = svc.store.object_intelligence("alice", "a")
    assert new["generation"] != gen
    assert new["objects"][0]["mask"] is None
    with pytest.raises(Conflict):
        svc.store.segment_input("alice", "a", 0, gen)
    plan = svc.store.reset_plan("alice")
    assert plan["region_embeddings"] == 2
    svc.store.reset("alice", plan["revision"], plan["plan_token"], "RESET INDEX")
    assert svc.store.object_intelligence("bob", "b")["objects"][0]["has_embedding"]
    with svc.store.connect() as c:
        assert (
            c.execute("SELECT count(*) FROM object_regions WHERE tenant='alice'").fetchone()[0] == 0
        )


def test_object_endpoints_auth(svc):
    submit(svc, "a")
    process(svc)
    headers = {"Authorization": "Bearer " + "A" * 32}
    wrong = {"Authorization": "Bearer " + "B" * 32}
    with TestClient(create_app(svc.settings, svc)) as c:
        endpoint = "/api/v1/media/a/object-intelligence"
        assert c.get(endpoint).status_code == 401
        assert c.get(endpoint, headers=wrong).status_code == 404
        a = c.get(endpoint, headers=headers)
        assert a.status_code == 200 and a.headers["Cache-Control"] == "private, no-store"
        gen = a.json()["generation"]
        assert (
            c.post(
                "/api/v1/media/a/segments/0", headers=wrong, json={"generation": gen}
            ).status_code
            == 404
        )
        res = c.post("/api/v1/media/a/segments/0", headers=headers, json={"generation": gen})
        assert res.status_code == 200, res.text
        assert decode_mask(res.json()["mask"]).any()
        assert (
            c.post(
                "/api/v1/search/objects",
                headers=headers,
                json={"media_id": "a", "seq": 0, "generation": gen, "limit": 13},
            ).status_code
            == 422
        )
