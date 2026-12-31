import io
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_core import FixtureEngine

from visual_core.config import Settings
from visual_core.tiling import flag_competing_labels
from visual_service.http_api import create_app
from visual_service.service import VisualService
from visual_web.visualization import (
    boxes_on_preview,
    decode_preview,
    evidence_label,
    raw_score_label,
)


def jpeg():
    out = io.BytesIO()
    Image.new("RGB", (100, 100), "white").save(out, "JPEG")
    return out.getvalue()


@pytest.fixture
def svc(tmp_path):
    return VisualService(
        Settings(
            data=tmp_path / "data",
            models=tmp_path / "models",
            tokens={"alice": "A" * 32, "bob": "B" * 32},
            admin_token="C" * 32,
            poll=0.01,
        ),
        FixtureEngine(),
    )


def pred(category, box, timestamp=None):
    return {
        "category": category,
        "kind": "object" if box else "scene",
        "box": box,
        "timestamp": timestamp,
        "score": 0.4,
        "uncertain": True,
        "score_type": "open_vocabulary_raw_score",
        "source": "open_vocabulary",
        "model": "IDEA-Research/grounding-dino-tiny",
        "sources": ["open_vocabulary", "tile"],
    }


def seed(svc, tenant, id, predictions, frames=None, preview=True, manual=()):
    with svc.store.connect(write=True) as c:
        c.execute(
            """INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated,frames)
                     VALUES(?,?,'test','test','g','done',0,?)""",
            (tenant, id, json.dumps(frames or [None])),
        )
        c.execute(
            "INSERT INTO media_details(tenant,media_id,preview,display_name) VALUES(?,?,?,?)",
            (tenant, id, jpeg() if preview else None, id + ".jpg"),
        )
        for seq, p in enumerate(predictions):
            c.execute(
                "INSERT INTO predictions VALUES(?,?,?,?,?,?,?)",
                (tenant, id, seq, p["kind"], p["category"], p["score"], json.dumps(p)),
            )
        for cat in {p["category"] for p in predictions} | set(manual):
            c.execute("INSERT INTO category_members VALUES(?,?,?,?)", (tenant, id, cat, 0.4))


def test_gallery_all_matching_keyset_actual_boxes_and_tenant(svc):
    dog = pred("object.animal.dog", [0.1, 0.1, 0.4, 0.4])
    cat = pred("object.animal.cat", [0.6, 0.6, 0.9, 0.9])
    for n in range(29):
        seed(svc, "alice", f"a{n:02d}", [dog, cat], preview=n % 2 == 0)
    seed(svc, "bob", "foreign", [dog])
    seed(
        svc,
        "alice",
        "video",
        [pred("object.animal.dog", [0.2, 0.2, 0.4, 0.4], 1.0)],
        frames=[0.0, 1.0],
    )
    seed(svc, "alice", "manual", [], manual=["object.animal.dog"])
    cursor = ""
    ids = []
    while True:
        page = svc.store.gallery("alice", cursor, 12, "object.animal.dog")
        assert page["total"] == 31
        assert len(page["results"]) <= 12
        for row in page["results"]:
            ids.append(row["id"])
            assert all(p["category"] == "object.animal.dog" for p in row["boxes"])
            if row["id"] == "video":
                assert (
                    row["localized_total"] == 1
                    and row["preview_box_count"] == 0
                    and not row["boxes"]
                )
            elif row["id"] == "manual":
                assert row["localized_total"] == 0 and row["boxes"] == []
            else:
                assert row["boxes"][0]["box"] == dog["box"]
                assert row["boxes"][0]["sources"] == dog["sources"]
                if row["preview_base64"]:
                    assert decode_preview(row["preview_base64"]) == jpeg()
        cursor = page["next_cursor"]
        if not cursor:
            break
    assert len(set(ids)) == 31 and "foreign" not in ids
    assert svc.store.gallery("bob", category="object.animal.dog")["total"] == 1


def test_gallery_scene_no_box_and_bounded_instances(svc):
    scene = pred("scene.urban.street", None)
    seed(
        svc,
        "alice",
        "many",
        [pred("object.animal.dog", [0.1, 0.1, 0.4, 0.4]) for _ in range(140)] + [scene],
    )
    row = svc.store.gallery("alice", category="object.animal.dog")["results"][0]
    assert (
        len(row["boxes"]) == 128
        and row["preview_box_count"] == 140
        and row["preview_boxes_truncated"]
    )
    row = svc.store.gallery("alice", category="scene.urban.street")["results"][0]
    assert row["boxes"] == [] and row["localized_total"] == 0
    seed(svc, "alice", "cup", [pred("object.household.cup", [0.1, 0.1, 0.2, 0.2])])
    directory = svc.store.category_directory("alice", "objects", "mug")
    assert directory["results"][0]["category"] == "object.household.cup"


def test_api_gallery_private_no_store_and_limits(svc):
    seed(svc, "alice", "a", [pred("object.animal.dog", [0.1, 0.1, 0.4, 0.4])])
    with TestClient(create_app(svc.settings, svc)) as c:
        assert c.get("/api/v1/gallery").status_code == 401
        headers = {"Authorization": "Bearer " + "A" * 32}
        r = c.get("/api/v1/gallery", headers=headers, params={"category": "object.animal.dog"})
        assert r.status_code == 200 and "no-store" in r.headers["cache-control"]
        assert r.json()["total"] == 1
        assert c.get("/api/v1/gallery", headers=headers, params={"limit": 13}).status_code == 422
        assert (
            c.get(
                "/api/v1/category-directory", headers={"Authorization": "Bearer " + "B" * 32}
            ).json()["results"]
            == []
        )


def test_selected_only_highlight_and_evidence():
    dog = pred("object.animal.dog", [0.1, 0.1, 0.4, 0.4])
    cat = pred("object.animal.cat", [0.6, 0.6, 0.9, 0.9])
    image = Image.open(
        io.BytesIO(
            boxes_on_preview(
                jpeg(), [dog, cat], highlight_category="object.animal.dog", show_labels=False
            )
        )
    )
    assert image.getpixel((10, 20)) != (255, 255, 255)
    assert image.getpixel((60, 65)) == (255, 255, 255)
    assert raw_score_label(dog) == "Grounding DINO raw 0.40"
    assert "Two detector families" in evidence_label(dog)
    assert "Image-level" in evidence_label(pred("scene.urban.street", None))
    alternatives = flag_competing_labels([dog, dict(cat, box=dog["box"])])
    assert (
        len(alternatives) == 2
        and alternatives[0]["competing_labels"][0]["category"] == "object.animal.cat"
    )
    assert "competing labels" in evidence_label(alternatives[0])
    assert alternatives[0]["score"] == 0.4


def test_model_admin_separate_auth_single_operation_and_pinned_key(svc, monkeypatch):
    from visual_core import model_registry

    started = threading.Event()
    release = threading.Event()
    calls = []

    def verify(root, key):
        calls.append(key)
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(model_registry, "verify", verify)
    headers = {"Authorization": "Bearer " + "A" * 32}
    admin = {**headers, "X-Visual-Admin-Token": "C" * 32}
    with TestClient(create_app(svc.settings, svc)) as c:
        data = {"model": "open_vocabulary", "action": "verify"}
        assert (
            c.post("/api/v1/admin/models/operation", headers=headers, json=data).status_code == 403
        )
        assert (
            c.post(
                "/api/v1/admin/models/operation",
                headers={**headers, "X-Visual-Admin-Token": "A" * 32},
                json=data,
            ).status_code
            == 403
        )
        assert (
            c.post(
                "/api/v1/admin/models/operation",
                headers={"X-Visual-Admin-Token": "C" * 32},
                json=data,
            ).status_code
            == 401
        )
        assert (
            c.post(
                "/api/v1/admin/models/operation",
                headers=admin,
                json={"model": "https://untrusted.invalid/", "action": "ensure"},
            ).status_code
            == 422
        )
        assert c.post("/api/v1/admin/models/operation", headers=admin, json=data).status_code == 202
        assert started.wait(5)
        assert c.post("/api/v1/admin/models/operation", headers=admin, json=data).status_code == 409
        release.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            op = c.get("/api/v1/admin/models/operation", headers=admin).json()
            if op["state"] == "done":
                break
            time.sleep(0.01)
        assert op["state"] == "done" and op["verified"]
        assert calls == ["open_vocabulary"]
        assert "root" not in op


def test_admin_credential_validation():
    with pytest.raises(ValueError):
        Settings(tokens={"user": "A" * 32}, admin_token="A" * 32)
