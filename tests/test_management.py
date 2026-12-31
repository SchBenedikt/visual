"""Management, generation fencing and ephemeral recognition regressions."""

import io
import threading

import pytest
from fastapi.testclient import TestClient
from test_core import FixtureEngine, png

from visual_core.config import Settings
from visual_core.engine import Options
from visual_core.store import Conflict, Missing, Store
from visual_service.http_api import create_app
from visual_service.service import LiveBusy, VisualService


@pytest.fixture
def svc(tmp_path):
    return VisualService(
        Settings(
            data=tmp_path / "data",
            models=tmp_path / "models",
            tokens={"alice": "A" * 32, "bob": "B" * 32},
            max_upload=8192,
            max_queue=20,
            max_batch=4,
            poll=0.01,
        ),
        FixtureEngine(),
    )


def submit(svc, id, tenant="alice", data=None, force=False, admission=None):
    return svc.submit(
        tenant,
        id,
        io.BytesIO(data or png()),
        "original.png",
        Options(retain_preview=False),
        force_reindex=force,
        admission=admission,
    )


def run(svc):
    job = svc.store.claim()
    assert job
    svc.process(job)
    return job


def reset(svc, tenant="alice", clear=False):
    plan = svc.store.reset_plan(tenant)
    return svc.store.reset(tenant, plan["revision"], plan["plan_token"], "RESET INDEX", clear)


def test_force_reindex_bypasses_cache_preserves_corrections_and_identical_original(svc):
    first = submit(svc, "a")
    run(svc)
    svc.store.correct("alice", "a", "object.animal.dog", "reject", {"box": None})
    assert submit(svc, "a")["reused"]
    assert submit(svc, "b")["reused"]
    fresh = submit(svc, "a", force=True)
    assert fresh["job_id"] and fresh["job_id"] != first["job_id"] and not fresh["reused"]
    run(svc)
    assert svc.store.get("alice", "a")["corrections"][0]["action"] == "reject"
    assert len(svc.store.correction_log("alice", "a")) == 1
    with pytest.raises(ValueError, match="same original"):
        submit(svc, "a", data=png("blue"), force=True)
    assert svc.store.get("alice", "a")["state"] == "done"


def test_delete_batch_is_atomic_tenant_scoped_and_fences_worker(svc):
    one = submit(svc, "a")
    current = svc.store.claim()
    submit(svc, "b", "bob")
    with pytest.raises(Missing):
        svc.store.delete_batch("alice", ["a", "b"])
    assert svc.store.get("alice", "a")["state"] == "running"
    assert svc.store.delete_batch("alice", ["a"]) == 1
    svc.process(current)
    with pytest.raises(Missing):
        svc.store.get("alice", "a")
    with pytest.raises(Missing):
        svc.store.job("alice", one["job_id"])
    assert svc.store.get("bob", "b")["state"] == "pending"
    assert svc.store.changes("alice", 0, 10)[-1]["action"] == "delete"
    for job, path in svc.store.cleanup_candidates():
        svc._safe_path(path).unlink(missing_ok=True)
        svc.store.clear_path(job)
    assert not svc.store.cleanup_candidates()


def test_reset_plan_stale_confirmations_and_tenant_isolation(svc):
    submit(svc, "a")
    run(svc)
    svc.store.correct("alice", "a", "object.animal.dog", "reject", {})
    svc.store.exclude("alice", "excluded", True)
    submit(svc, "b", "bob")
    plan = svc.store.reset_plan("alice")
    assert plan["media"] == 1 and plan["corrections"] == 1 and plan["exclusions"] == 1
    with pytest.raises(ValueError):
        svc.store.reset("alice", plan["revision"], plan["plan_token"], "reset")
    submit(svc, "c")
    with pytest.raises(Conflict):
        svc.store.reset("alice", plan["revision"], plan["plan_token"], "RESET INDEX")
    before = svc.store.reset_plan("alice")
    result = reset(svc)
    assert result["media"] == 2 and result["exclusions_cleared"] == 0
    assert svc.store.stats("alice") == {"media": {}, "jobs": {}}
    assert svc.store.get("bob", "b")["state"] == "pending"
    assert svc.store.reset_plan("alice")["exclusions"] == 1
    changes = svc.store.changes("alice", 0, 100)
    assert [r["seq"] for r in changes] == list(range(1, len(changes) + 1))
    assert {r["media_id"] for r in changes if r["seq"] > before["revision"]} == {"a", "c"}
    assert all(r["action"] == "delete" for r in changes if r["seq"] > before["revision"])
    assert submit(svc, "excluded")["state"] == "excluded"
    p = svc.store.reset_plan("alice")
    assert reset(svc, clear=True)["exclusions_cleared"] == 1
    with pytest.raises(Conflict):
        svc.store.reset("alice", p["revision"], p["plan_token"], "RESET INDEX")
    assert submit(svc, "excluded")["state"] == "queued"
    assert svc.store.integrity() == ["ok"]


def test_reset_during_running_and_upload_admission(svc):
    old = submit(svc, "a")
    job = svc.store.claim()
    admission = svc.store.admission_fence("alice")
    assert svc.store.progress(job, "detection", 0, 1)
    reset(svc)
    assert not svc.store.progress(job, "semantics", 0, 1)
    with pytest.raises(Conflict):
        submit(svc, "a", admission=admission)
    new = submit(svc, "a")
    assert new["job_id"] != old["job_id"]
    svc.process(job)
    assert svc.store.get("alice", "a")["state"] == "pending"
    run(svc)
    assert svc.store.get("alice", "a")["state"] == "done"


def test_reset_during_spool_write_rejects_stale_request(svc):
    started = threading.Event()
    release = threading.Event()
    errors = []

    class BlockingSource(io.BytesIO):
        def read(self, *args):
            started.set()
            assert release.wait(5)
            return super().read(*args)

    def upload():
        try:
            svc.submit("alice", "a", BlockingSource(png()), "test.png")
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=upload)
    t.start()
    assert started.wait(5)
    reset(svc)
    release.set()
    t.join(5)
    assert not t.is_alive() and isinstance(errors[0], Conflict)
    assert list(svc.spool.glob("*.upload")) == []
    assert svc.store.stats("alice")["media"] == {}


def test_previews_and_finished_jobs_leave_media_and_other_tenants(svc):
    submit(svc, "a")
    run(svc)
    submit(svc, "b", "bob")
    run(svc)
    with svc.store.connect(write=True) as c:
        c.execute("UPDATE media_details SET preview=?", (b"test-preview",))
    submit(svc, "c", data=png("blue"))
    before = svc.store.reset_plan("alice")
    with pytest.raises(Missing):
        svc.store.clear_previews("alice", ["a", "b"])
    assert svc.store.clear_previews("alice", ["a"]) == 1
    assert svc.store.preview("bob", "b") == b"test-preview"
    with pytest.raises(Missing):
        svc.store.preview("alice", "a")
    assert svc.store.changes("alice", before["revision"], 10)[0]["action"] == "upsert"
    assert svc.store.clear_finished_jobs("alice") == 1
    assert svc.store.stats("alice")["jobs"] == {"queued": 1}
    assert svc.store.stats("bob")["jobs"] == {"done": 1}
    assert svc.store.get("alice", "a")["state"] == "done"


def test_actual_durable_stage_and_cancel_fence(svc):
    seen = []

    class ProgressEngine(FixtureEngine):
        def analyze_with_progress(self, path, suffix, options, progress):
            progress("decoding", 0, 1)
            progress("discovery", 0, 1)
            seen.append(svc.store.job("alice", job["id"])["progress"])
            progress("detection", 0, 1, 3)
            assert svc.store.job("alice", job["id"])["progress"]["detector_passes_completed"] == 3
            svc.store.cancel("alice", job["id"])
            progress("semantics", 0, 1)  # raises cancellation before next model stage
            pytest.fail("Cancelled worker continued")

    svc.engine = ProgressEngine()
    submit(svc, "a")
    job = svc.store.claim()
    svc.process(job)
    assert seen[0]["stage"] == "discovery" and seen[0]["frames_planned"] == 1
    assert seen[0]["elapsed_seconds"] >= 0
    assert svc.store.job("alice", job["id"])["progress"]["stage"] == "cancelled"
    assert not svc.store.progress(job, "finalizing", 1, 1)
    with pytest.raises(Missing):
        svc.store.job("bob", job["id"])


def test_schema4_migration_preserves_existing_index(svc):
    submit(svc, "a")
    run(svc)
    with svc.store.connect(write=True) as c:
        c.execute("DROP TABLE job_progress")
        c.execute("DROP TABLE tenant_reset_epoch")
        c.execute("DROP TABLE retired_spool")
        c.execute("PRAGMA user_version=4")
    migrated = Store(svc.store.path)
    assert migrated.get("alice", "a")["state"] == "done"
    with migrated.connect() as c:
        assert c.execute("PRAGMA user_version").fetchone()[0] == 6


def test_api_confirmation_isolation_auth_and_ephemeral_camera(svc):
    a = {"Authorization": "Bearer " + "A" * 32}
    b = {"Authorization": "Bearer " + "B" * 32}
    with TestClient(create_app(svc.settings, svc)) as client:
        assert client.get("/api/v1/management/reset-plan").status_code == 401
        before = client.get("/api/v1/stats", headers=a).json()
        response = client.post(
            "/api/v1/live/recognize", headers=a, files={"file": ("camera.png", png(), "image/png")}
        )
        assert response.status_code == 200, response.text
        assert response.json()["retained"] is False
        assert response.json()["quality_mode"] == "automatic"
        assert client.get("/api/v1/stats", headers=a).json() == before
        assert not list(svc.spool.glob("*.upload"))
        assert (
            client.post("/api/v1/live/recognize", files={"file": ("x", png())}).status_code == 401
        )
        assert (
            client.post(
                "/api/v1/live/recognize", headers=a, files={"file": ("x", b"bad image")}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/live/recognize", headers=a, files={"file": ("x", b"x" * 8193)}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/management/reset", headers=a, json={"confirmation": "yes"}
            ).status_code
            == 422
        )
        plan = client.get("/api/v1/management/reset-plan", headers=b).json()
        assert (
            client.post(
                "/api/v1/management/reset", headers=a, json={**plan, "confirmation": "RESET INDEX"}
            ).status_code
            == 409
        )
        plan = client.get("/api/v1/management/reset-plan", headers=a).json()
        r = client.post(
            "/api/v1/management/reset", headers=a, json={**plan, "confirmation": "RESET INDEX"}
        )
        assert r.status_code == 200, r.text


def test_live_backpressure_and_existing_queue_priority(svc):
    assert svc.live_slot.acquire(False)
    try:
        with pytest.raises(LiveBusy):
            svc.recognize_live("alice", io.BytesIO(png()))
    finally:
        svc.live_slot.release()
    submit(svc, "a")
    with pytest.raises(LiveBusy):
        svc.recognize_live("bob", io.BytesIO(png()))
    run(svc)
    assert svc.recognize_live("bob", io.BytesIO(png()))["retained"] is False
