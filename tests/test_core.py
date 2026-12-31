import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from visual_core.config import Settings
from visual_core.engine import EMBEDDING_VERSION, Options
from visual_core.media import image_rgb
from visual_core.store import Missing, QueueFull
from visual_service.http_api import create_app
from visual_service.service import VisualService


class FixtureEngine:
    # Deterministic service integration fixture only; real inference tested separately.
    def analyze(self, path, suffix, options):
        img = image_rgb(path.read_bytes(), 10000)
        color = np.asarray(img).mean(axis=(0, 1))
        v = color + 1
        return {
            "predictions": [
                {
                    "category": "object.animal.dog",
                    "score": 0.9,
                    "kind": "object",
                    "box": [0, 0, 1, 1],
                    "model": "fixture",
                    "revision": "fixture",
                    "uncertain": False,
                    "timestamp": None,
                }
            ],
            "ocr": [{"text": "private text"}] if options.ocr else [],
            "frames": [None],
            "embedding": v,
            "embedding_version": EMBEDDING_VERSION,
        }

    def text_embedding(self, text):
        return np.array([1, 0, 0], dtype=np.float32)

    def analyze_image(self, img, options):
        return [], np.asarray(img).mean(axis=(0, 1)) + 1, None

    def status(self):
        return {"fixture": True}


def png(color="red"):
    out = io.BytesIO()
    Image.new("RGB", (20, 20), color).save(out, format="PNG")
    return out.getvalue()


@pytest.fixture
def service(tmp_path):
    s = Settings(
        data=tmp_path / "data",
        models=tmp_path / "models",
        tokens={"alice": "A" * 32, "bob": "B" * 32},
        max_queue=4,
        max_batch=2,
        max_upload=2000,
        poll=0.01,
    )
    return VisualService(s, FixtureEngine())


def submit(s, id, tenant="alice", data=None, options=None):
    return s.submit(tenant, id, io.BytesIO(data or png()), "test.png", options)


def process(s):
    j = s.store.claim()
    assert j
    s.process(j)
    return j


def test_idempotency_and_duplicate_isolation(service):
    one = submit(service, "a")
    assert one["state"] == "queued"
    assert submit(service, "a")["job_id"] == one["job_id"]
    process(service)
    two = submit(service, "b")
    assert two["reused"] and two["state"] == "done"
    three = submit(service, "b", "bob")
    assert not three["reused"]
    with pytest.raises(Missing):
        service.store.get("bob", "a")


def test_cancel_after_claim_fences_completion(service):
    one = submit(service, "a")
    j = service.store.claim()
    assert service.store.cancel("alice", one["job_id"]) == "cancelled"
    service.process(j)
    assert service.store.get("alice", "a")["state"] == "cancelled"
    assert service.store.get("alice", "a")["predictions"] == []


def test_delete_and_recreate_fences_old_result(service):
    submit(service, "a")
    old = service.store.claim()
    service.store.delete("alice", "a")
    submit(service, "a", data=png("blue"))
    service.process(old)
    assert service.store.get("alice", "a")["state"] == "pending"
    process(service)
    assert service.store.get("alice", "a")["state"] == "done"
    assert [v["action"] for v in service.store.changes("alice", 0, 10)] == [
        "upsert",
        "delete",
        "upsert",
        "upsert",
    ]


def test_recover_resumes_job(service):
    submit(service, "a")
    j = service.store.claim()
    service.store.recover()
    j2 = service.store.claim()
    assert j2["id"] == j["id"] and j2["attempts"] == 2
    service.process(j2)
    assert service.store.job("alice", j["id"])["state"] == "done"


def test_corrections_survive_reindex(service):
    submit(service, "a")
    process(service)
    service.store.correct("alice", "a", "object.animal.dog", "reject", {"box": None})
    assert service.store.get("alice", "a")["predictions"] == []
    submit(service, "a", data=png("blue"))
    process(service)
    assert service.store.get("alice", "a")["predictions"] == []
    assert service.store.categories("alice", "object.", "", 10) == []


def test_search_filters_tenant_version_and_ocr(service):
    submit(service, "a", options=Options(ocr=True))
    process(service)
    submit(service, "b", "bob", options=Options(ocr=True))
    process(service)
    q = np.array([1, 0, 0])
    assert [
        v["id"] for v in service.store.search("alice", q, EMBEDDING_VERSION, keyword="private text")
    ] == ["a"]
    assert service.store.search("alice", q, "wrong") == []
    assert service.store.search("alice", q, EMBEDDING_VERSION, category="object.animal.cat") == []
    assert (
        service.store.search(
            "alice", q, EMBEDDING_VERSION, category="object.animal.dog", minimum=0.95
        )
        == []
    )
    assert service.store.batch("alice", ["a", "b"])[1] is None
    assert service.store.search("bob", q, EMBEDDING_VERSION)[0]["id"] == "b"
    service.store.delete("alice", "a")
    assert service.store.search("alice", q, EMBEDDING_VERSION, keyword="private") == []


def test_queue_bounds_and_corrupt_file(service):
    for i in range(4):
        submit(service, str(i))
    with pytest.raises(QueueFull):
        submit(service, "more")
    assert len(list(service.spool.glob("*.upload"))) == 4
    for _ in range(4):
        process(service)
    submit(service, "bad", data=b"bad")
    process(service)
    assert service.store.get("alice", "bad")["state"] == "failed"


def test_limits(service):
    with pytest.raises(ValueError):
        submit(service, "../bad")
    with pytest.raises(ValueError):
        submit(service, "large", data=b"x" * 2001)
    with pytest.raises(ValueError):
        image_rgb(png(), 10)
    with pytest.raises(ValueError):
        Settings(tokens={"a": "short"})
    assert not list(service.spool.glob("*.upload"))


def test_api_auth_and_end_to_end(service):
    import time

    app = create_app(service.settings, service)
    a = {"Authorization": "Bearer " + "A" * 32}
    b = {"Authorization": "Bearer " + "B" * 32}
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/api/v1/stats").status_code == 401
        r = c.post(
            "/api/v1/analyze",
            headers=a,
            files={"file": ("a.png", png(), "image/png")},
            data={"media_id": "x"},
        )
        assert r.status_code == 202, r.text
        id = r.json()["job_id"]
        for _ in range(200):
            if c.get("/api/v1/jobs/" + id, headers=a).json()["state"] == "done":
                break
            time.sleep(0.01)
        assert c.get("/api/v1/jobs/" + id, headers=b).status_code == 404
        r = c.get("/api/v1/media/x", headers=a)
        assert r.status_code == 200 and r.json()["state"] == "done"
        assert (
            c.get("/api/v1/media/x", headers={**a, "If-None-Match": r.headers["etag"]}).status_code
            == 304
        )
        assert c.get("/api/v1/media/x", headers=b).status_code == 404
        assert c.post("/api/v1/media/batch", headers=b, json={"ids": ["x"]}).json()["results"] == [
            None
        ]
        assert (
            c.post("/api/v1/search", headers=a, json={"text": "dog"}).json()["results"][0]["id"]
            == "x"
        )
        assert c.post("/api/v1/search", headers=b, json={"text": "dog"}).json()["results"] == []
        assert c.delete("/api/v1/media/x", headers=b).status_code == 404
        assert c.delete("/api/v1/media/x", headers=a).status_code == 204


def test_integrity_backup(service, tmp_path):
    submit(service, "a")
    process(service)
    assert service.store.integrity() == ["ok"]
    p = tmp_path / "backup.sqlite"
    service.store.backup(p)
    from visual_core.store import Store

    assert Store(p).get("alice", "a")["state"] == "done"


def test_model_registry_manifest_rejects_bad_hash(tmp_path):
    import json

    from visual_core.model_registry import MODELS, verify

    repo, rev = MODELS["detector"]
    d = tmp_path / repo.split("/")[-1]
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"fake")
    (d / "visual-manifest.json").write_text(
        json.dumps(
            {
                "model": repo,
                "revision": rev,
                "files": {"model.safetensors": {"size": 4, "sha256": "0" * 64}},
            }
        )
    )
    with pytest.raises(RuntimeError):
        verify(tmp_path, "detector")


def test_ann_snapshot_isolation_and_stale_fallback(service, tmp_path):
    from importlib.util import find_spec

    if find_spec("faiss") is None:
        pytest.skip("FAISS is not installed")
    from visual_core.ann import Snapshot, build

    s = service.store
    rng = np.random.default_rng(42)
    with s.connect(write=True) as c:
        for i in range(180):
            v = rng.normal(size=16).astype("<f4")
            v /= np.linalg.norm(v)
            c.execute(
                """INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated,embedding_version,embedding)
                 VALUES('alice',?,?,?,'1','done',0,?,?)""",
                (f"a{i}", f"h{i}", "test", EMBEDDING_VERSION, v.tobytes()),
            )
    root = tmp_path / "ann"
    build(s, root, "alice", EMBEDDING_VERSION, nlist=4, train_max=180, nprobe=4)
    snapshot = Snapshot(s, root)
    q = rng.normal(size=16).astype("float32")
    hits = snapshot.search("alice", EMBEDDING_VERSION, q, 5)
    assert hits and len(hits) == 5 and all(h["id"].startswith("a") for h in hits)
    assert snapshot.search("bob", EMBEDDING_VERSION, q, 5) is None
    s.delete("alice", hits[0]["id"])
    assert snapshot.search("alice", EMBEDDING_VERSION, q, 5) is None


def test_category_counts_and_exclusion(service):
    submit(service, "a")
    process(service)
    assert service.store.categories("alice", "object.", "", 20) == ["object.animal.dog"]
    assert service.store.by_category("alice", "object.animal.dog", "", 10)[0]["id"] == "a"
    service.store.correct("alice", "a", "object.animal.dog", "reject", {"box": None})
    assert service.store.by_category("alice", "object.animal.dog", "", 10) == []
    service.store.exclude("alice", "a", True)
    with pytest.raises(Missing):
        service.store.get("alice", "a")
    assert submit(service, "a")["state"] == "excluded"
    service.store.exclude("alice", "a", False)
    assert submit(service, "a")["state"] == "queued"
    process(service)
    assert service.store.categories("alice", "object.", "", 20) == ["object.animal.dog"]


def test_tenant_sync_cursors_do_not_reveal_other_tenant_activity(service):
    submit(service, "a")
    process(service)
    submit(service, "b", "bob")
    process(service)
    assert submit(service, "a2")["state"] == "done"
    assert [r["seq"] for r in service.store.changes("alice", 0, 10)] == list(range(1, 4))
    assert [r["seq"] for r in service.store.changes("bob", 0, 10)] == [1, 2]


def test_database_failure_retains_staged_input(service, monkeypatch):
    submit(service, "a")
    j = service.store.claim()

    def failure(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(service.store, "complete", failure)
    monkeypatch.setattr(service.store, "fail", failure)
    with pytest.raises(RuntimeError):
        service.process(j)
    assert Path(j["path"]).is_file()


def test_media_preview_pagination_and_history_are_tenant_scoped(service, monkeypatch):
    from visual_core.media import thumbnail_jpeg

    original = service.engine.analyze

    def analyze(path, suffix, options):
        result = original(path, suffix, options)
        if options.retain_preview:
            result["preview"] = thumbnail_jpeg(image_rgb(path.read_bytes(), 10000))
        result["analysis"] = {"profile": options.profile, "frames": []}
        return result

    monkeypatch.setattr(service.engine, "analyze", analyze)
    submit(service, "a", options=Options(retain_preview=True))
    process(service)
    submit(service, "b")
    process(service)
    submit(service, "z", "bob", options=Options(retain_preview=True))
    process(service)
    a = {"Authorization": "Bearer " + "A" * 32}
    b = {"Authorization": "Bearer " + "B" * 32}
    with TestClient(create_app(service.settings, service)) as c:
        first = c.get("/api/v1/media", headers=a, params={"limit": 1}).json()
        assert first["results"][0]["id"] == "a" and first["next_cursor"] == "a"
        assert (
            c.get("/api/v1/media", headers=a, params={"after": "a", "limit": 1}).json()["results"][
                0
            ]["id"]
            == "b"
        )
        assert c.get("/api/v1/media/a/preview", headers=a).headers["content-type"] == "image/jpeg"
        assert c.get("/api/v1/media/a/preview", headers=b).status_code == 404
        assert c.get("/api/v1/media/b/preview", headers=a).status_code == 404
        assert c.get("/api/v1/media/a/preview").status_code == 401
        assert (
            c.get("/api/v1/media/a/preview", headers=a).headers["cache-control"]
            == "private, no-store"
        )
        assert c.get("/api/v1/media/z", headers=a).status_code == 404
        for action in ("confirm", "reject"):
            assert (
                c.post(
                    "/api/v1/media/a/corrections",
                    headers=a,
                    json={"category": "object.animal.dog", "action": action},
                ).status_code
                == 200
            )
        assert [
            x["action"]
            for x in c.get("/api/v1/media/a/correction-history", headers=a).json()["results"]
        ] == ["confirm", "reject"]
        assert c.get("/api/v1/media/a/correction-history", headers=b).status_code == 404
        assert c.get("/api/v1/overview", headers=a).json()["media"]["done"] == 2
        assert (
            c.get("/api/v1/search/keyword", headers=b, params={"text": "dog"}).json()["results"][0][
                "id"
            ]
            == "z"
        )
        c.delete("/api/v1/media/a", headers=a)
        assert c.get("/api/v1/media/a/preview", headers=a).status_code == 404


def test_correction_rejects_nonfinite_box(service):
    submit(service, "a")
    process(service)
    headers = {"Authorization": "Bearer " + "A" * 32, "Content-Type": "application/json"}
    with TestClient(create_app(service.settings, service)) as c:
        response = c.post(
            "/api/v1/media/a/corrections",
            headers=headers,
            content='{"category":"object.animal.dog","action":"confirm","box":[NaN,0,1,1]}',
        )
        assert response.status_code == 422
        assert c.get("/api/v1/media/a/correction-history", headers=headers).json()["results"] == []


def test_batch_upload_export_and_openapi_security(service):
    import csv
    import json
    import time

    app = create_app(service.settings, service)
    a = {"Authorization": "Bearer " + "A" * 32}
    b = {"Authorization": "Bearer " + "B" * 32}
    with TestClient(app) as c:
        paths = c.get("/openapi.json").json()["paths"]
        assert paths["/api/v1/media/{id}/export"]["get"]["security"] == [{"TenantBearer": []}]
        assert paths["/api/v1/admin/models/operation"]["post"]["security"] == [
            {"TenantBearer": [], "ModelAdmin": []}
        ]
        assert "security" not in paths["/health"]["get"]
        data = {"ids": json.dumps(["first", "second"]), "configuration": json.dumps({"ocr": True})}
        files = [
            ("files", ("1.png", png(), "image/png")),
            ("files", ("2.png", png("blue"), "image/png")),
        ]
        assert c.post("/api/v1/analyze/batch", data=data, files=files).status_code == 401
        r = c.post("/api/v1/analyze/batch", data=data, files=files, headers=a)
        assert r.status_code == 202
        results = r.json()["results"]
        assert [x["media_id"] for x in results] == ["first", "second"]
        for _ in range(200):
            if all(
                c.get(f"/api/v1/media/{name}", headers=a).json()["state"] == "done"
                for name in ("first", "second")
            ):
                break
            time.sleep(0.01)
        assert c.get("/api/v1/media/first", headers=a).json()["state"] == "done"
        for fmt in ("json", "csv"):
            url = f"/api/v1/media/first/export?format={fmt}"
            assert c.get(url).status_code == 401
            assert c.get(url, headers=b).status_code == 404
            response = c.get(url, headers=a)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "private, no-store"
            assert (
                response.headers["content-disposition"]
                == f'attachment; filename="visual-result.{fmt}"'
            )
            assert response.headers["x-content-type-options"] == "nosniff"
            if fmt == "json":
                assert response.json() == c.get("/api/v1/media/first", headers=a).json()
            else:
                rows = list(csv.DictReader(io.StringIO(response.text)))
                assert rows[0]["category"] == "object.animal.dog"
                assert rows[1]["ocr_text"] == "private text"
        assert c.get("/api/v1/media/first/export?format=zip", headers=a).status_code == 422
        assert (
            c.post(
                "/api/v1/analyze/batch",
                headers=a,
                files=files,
                data={"ids": json.dumps(["same", "same"])},
            ).status_code
            == 422
        )
