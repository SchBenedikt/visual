"""Versioned, tenant-scoped HTTP API. The API does not fetch arbitrary URLs."""

import hashlib
import json
import math
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Path, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from visual_core.config import Settings
from visual_core.engine import EMBEDDING_VERSION, Options
from visual_core.export import recognition_csv
from visual_core.media import image_rgb
from visual_core.store import Conflict, Missing, QueueFull, dumps, valid_id
from visual_core.taxonomy import CATEGORIES, VERSION

from .service import LIVE_FRAME_BYTES, LIVE_FRAME_PIXELS, LiveBusy, ModelAdminBusy, VisualService


class AnalyzeOptions(BaseModel):
    profile: Literal["automatic", "fast", "balanced", "accurate", "maximum"] = "automatic"
    objects: bool = True
    scenes: bool = True
    attributes: bool = True
    activities: bool = True
    events: bool = False
    embeddings: bool = True
    ocr: bool = False
    tiling: Literal["auto", "off", "on"] = "auto"
    tile_size: int | None = Field(default=None, ge=128, le=2048)
    tile_budget: int | None = Field(default=None, ge=1, le=16)
    tile_overlap: float = Field(default=0.2, ge=0, le=0.5)
    object_threshold: float | None = Field(default=None, ge=0.05, le=0.99)
    retain_preview: bool = False
    detector: Literal["detector", "detector_fast", "detector_v2"] = "detector"
    custom_labels: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(
        default_factory=list, max_length=16
    )
    extended_vocabulary: Literal["auto", "off", "required"] = "auto"
    extended_budget: int | None = Field(default=None, ge=1, le=12)
    extended_threshold: float | None = Field(default=None, ge=0.1, le=0.95)
    detect_people: bool = True
    region_embeddings: bool = True
    generative: bool = True


class BatchIds(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=1000)


class SelectedMedia(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=100)
    confirmation: Literal["DELETE SELECTED"]


class ClearPreviews(BaseModel):
    confirmation: Literal["CLEAR PREVIEWS"]
    ids: list[str] | None = Field(default=None, min_length=1, max_length=100)


class ClearJobs(BaseModel):
    confirmation: Literal["CLEAR FINISHED JOBS"]


class ResetIndex(BaseModel):
    revision: int = Field(ge=0)
    plan_token: str = Field(pattern=r"^[a-f0-9]{64}$")
    confirmation: Literal["RESET INDEX"]
    clear_exclusions: bool = False


class ModelOperation(BaseModel):
    model: Literal[
        "detector",
        "semantic",
        "detector_fast",
        "detector_v2",
        "open_vocabulary",
        "open_vocabulary_owl",
        "generative",
        "segmentation",
    ]
    action: Literal["verify", "ensure"]


class SearchRequest(BaseModel):
    text: str = Field(min_length=1, max_length=512)
    keyword: str | None = Field(default=None, max_length=256)
    category: str | None = Field(default=None, max_length=120)
    min_confidence: float = Field(default=0, ge=0, le=1)
    after: datetime | None = None
    before: datetime | None = None
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0, le=1000)
    approximate: bool = False


class SimilarRequest(BaseModel):
    media_id: str = Field(min_length=1, max_length=160)
    limit: int = Field(default=20, ge=1, le=100)


class SegmentRequest(BaseModel):
    generation: str = Field(pattern=r"^[0-9a-f]{32}$")


class ObjectSearch(SegmentRequest):
    media_id: str = Field(min_length=1, max_length=160)
    seq: int = Field(ge=0, le=100000)
    limit: int = Field(default=12, ge=1, le=12)
    category_only: bool = False


class Correction(BaseModel):
    category: str = Field(min_length=1, max_length=120)
    action: Literal["confirm", "reject"]
    box: list[float] | None = Field(default=None, min_length=4, max_length=4)


def utc(value):
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def options(value):
    try:
        return Options(**AnalyzeOptions.model_validate_json(value).model_dump())
    except (ValueError, ValidationError) as e:
        raise HTTPException(422, "invalid_options") from e


class Gate:
    """Authenticate before multipart parsing; bound counted request bytes and rates."""

    def __init__(self, app, settings, store):
        self.app = app
        self.settings = settings
        self.store = store
        self.requests = defaultdict(deque)
        self.active_uploads = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        path = scope["path"]
        if path not in ("/health", "/ready", "/docs", "/openapi.json", "/redoc"):
            auth = headers.get(b"authorization", b"").decode("latin1")
            key = self.settings.tenant(auth[7:]) if auth.startswith("Bearer ") else None
            if key is None:
                return await JSONResponse(
                    {"error": "unauthorized"}, 401, headers={"WWW-Authenticate": "Bearer"}
                )(scope, receive, send)
            scope.setdefault("state", {})["tenant"] = key
            now = time.monotonic()
            history = self.requests[key]
            while history and history[0] < now - 60:
                history.popleft()
            if len(history) >= 600:
                return await JSONResponse({"error": "rate_limited"}, 429)(scope, receive, send)
            history.append(now)
            if path.startswith("/api/v1/admin/"):
                token = headers.get(b"x-visual-admin-token", b"").decode("latin1")
                if not self.settings.model_admin(token):
                    return await JSONResponse({"error": "model_admin_required"}, 403)(
                        scope, receive, send
                    )
            if path.endswith(("/analyze", "/analyze/batch")):
                scope["state"]["admission"] = await run_in_threadpool(
                    self.store.admission_fence, key
                )
        max_body = (
            self.settings.max_upload * self.settings.max_batch + 1024 * 1024
            if path.endswith("/analyze/batch")
            else min(self.settings.max_upload, LIVE_FRAME_BYTES) + 1024 * 1024
            if path.endswith("/live/recognize")
            else self.settings.max_upload + 1024 * 1024
            if path.endswith(("/analyze", "/search/image"))
            else 1024 * 1024
        )
        try:
            length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await JSONResponse({"error": "invalid_length"}, 400)(scope, receive, send)
        if length > max_body:
            return await JSONResponse({"error": "request_too_large"}, 413)(scope, receive, send)
        count = 0

        async def limited():
            nonlocal count
            msg = await receive()
            count += len(msg.get("body", b""))
            if count > max_body:
                raise HTTPException(413, "request_too_large")
            return msg

        upload = path.endswith(("/analyze", "/analyze/batch", "/search/image", "/live/recognize"))
        if upload:
            if self.active_uploads >= 4:
                return await JSONResponse(
                    {"error": "uploads_busy"}, 429, headers={"Retry-After": "5"}
                )(scope, receive, send)
            self.active_uploads += 1

        async def secured(message):
            if message["type"] == "http.response.start" and path.startswith("/api/"):
                headers = message.setdefault("headers", [])
                if not any(k.lower() == b"cache-control" for k, v in headers):
                    headers.append((b"cache-control", b"private, no-store"))
            await send(message)

        try:
            return await self.app(scope, limited, secured)
        finally:
            if upload:
                self.active_uploads -= 1


def create_app(settings=None, service=None):
    settings = settings or Settings.from_env()
    svc = service or VisualService(settings)

    @asynccontextmanager
    async def lifespan(app):
        svc.start()
        try:
            yield
        finally:
            await run_in_threadpool(svc.stop)

    app = FastAPI(title="Visual", version="0.1.0", lifespan=lifespan)
    app.add_middleware(Gate, settings=settings, store=svc.store)
    app.state.service = svc

    # Gate performs auth before parsing; document that existing contract in
    # OpenAPI without adding a second authentication path or parsing requests.
    builtin_openapi = app.openapi

    def secured_openapi():
        schema = builtin_openapi()
        schemes = schema.setdefault("components", {}).setdefault("securitySchemes", {})
        schemes["TenantBearer"] = {"type": "http", "scheme": "bearer"}
        schemes["ModelAdmin"] = {
            "type": "apiKey",
            "in": "header",
            "name": "X-Visual-Admin-Token",
        }
        for path, methods in schema.get("paths", {}).items():
            if not (path.startswith("/api/v1/") or path == "/metrics"):
                continue
            auth = {"TenantBearer": []}
            if path.startswith("/api/v1/admin/"):
                auth["ModelAdmin"] = []
            for method, operation in methods.items():
                if method in {"get", "post", "put", "patch", "delete", "head", "options"}:
                    operation["security"] = [dict(auth)]
        return schema

    app.openapi = secured_openapi

    def tenant(request):
        return request.state.tenant

    @app.exception_handler(Missing)
    async def missing(request, exc):
        return JSONResponse({"error": "not_found"}, 404)

    @app.exception_handler(QueueFull)
    async def full(request, exc):
        return JSONResponse({"error": "queue_full"}, 429, headers={"Retry-After": "5"})

    @app.exception_handler(Conflict)
    async def conflict(request, exc):
        return JSONResponse({"error": "index_changed"}, 409)

    @app.exception_handler(LiveBusy)
    async def live_busy(request, exc):
        return JSONResponse({"error": "recognition_busy"}, 429, headers={"Retry-After": "5"})

    @app.exception_handler(ModelAdminBusy)
    async def model_busy(request, exc):
        return JSONResponse({"error": "model_maintenance_busy"}, 409)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"error": "invalid_request"}, 422)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return JSONResponse({"error": exc.detail}, exc.status_code, headers=exc.headers)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        from visual_core.model_registry import MODELS, REQUIRED_MODELS

        available = all(
            (settings.models / repo.split("/")[-1] / "visual-manifest.json").is_file()
            for repo, _ in [MODELS[key] for key in REQUIRED_MODELS]
        )
        worker = svc.worker is not None and svc.worker.is_alive()
        return JSONResponse(
            {
                "ready": available and worker,
                "worker": worker,
                "model_files_present": available,
                "extended_model_files_present": (
                    settings.models
                    / MODELS["open_vocabulary"][0].split("/")[-1]
                    / "visual-manifest.json"
                ).is_file(),
            },
            200 if available and worker else 503,
        )

    @app.get("/api/v1/info")
    def info():
        return {
            "name": "Visual",
            "version": "0.1.0",
            "taxonomy_version": VERSION,
            "embedding_version": EMBEDDING_VERSION,
        }

    @app.get("/api/v1/capabilities")
    def capabilities():
        return {
            "objects": True,
            "scenes": True,
            "attributes": True,
            "activities": "uncalibrated",
            "events": "opt-in, uncertain",
            "ocr": "optional",
            "semantic_search": True,
            "video": "sampled",
            "captioning": "unverified Florence object proposals when model installed",
            "object_intelligence": svc.engine.status().get("object_intelligence", {}),
            "source_specialization": svc.engine.status().get("source_specialization", {}),
            "extended_vocabulary": svc.engine.status().get("extended_vocabulary", {}),
            "materials": "unlocalized hypotheses, raw sigmoid scores",
            "face_identity": False,
            "tiling": {"max_budget": 16, "box_format": "normalized_xyxy", "scores": "uncalibrated"},
            "previews": "opt-in JPEG; full originals are not retained",
            "live_recognition": {
                "mode": "explicit camera snapshots",
                "max_bytes": min(settings.max_upload, LIVE_FRAME_BYTES),
                "max_pixels": min(settings.max_pixels, LIVE_FRAME_PIXELS),
                "retained": False,
                "concurrent_frames": 1,
            },
            "management": {"batch_delete_max": 100, "force_reindex": True, "tenant_reset": True},
            "exports": {"formats": ["json", "csv"], "annotated_preview": "client-rendered"},
            "max_batch": settings.max_batch,
            "max_upload_bytes": settings.max_upload,
        }

    @app.get("/api/v1/models")
    @app.get("/api/v1/models/status")
    def models():
        return svc.engine.status()

    @app.get("/api/v1/admin/models/operation")
    def model_operation_status(request: Request):
        return svc.model_operation_status()

    @app.post("/api/v1/admin/models/operation", status_code=202)
    def model_operation(request: Request, body: ModelOperation):
        return svc.start_model_operation(body.model, body.action)

    @app.post("/api/v1/analyze", status_code=202)
    def analyze(
        request: Request,
        file: Annotated[UploadFile, File()],
        media_id: Annotated[str, Form()],
        configuration: Annotated[str, Form()] = "{}",
        priority: Annotated[int, Form(ge=-10, le=10)] = 0,
        captured: Annotated[datetime | None, Form()] = None,
        force_reindex: Annotated[bool, Form()] = False,
    ):
        return svc.submit(
            tenant(request),
            media_id,
            file.file,
            file.filename,
            options(configuration),
            priority,
            utc(captured),
            force_reindex=force_reindex,
            admission=request.state.admission,
        )

    @app.post("/api/v1/analyze/batch", status_code=202)
    def analyze_batch(
        request: Request,
        files: Annotated[list[UploadFile], File()],
        ids: Annotated[str, Form()],
        configuration: Annotated[str, Form()] = "{}",
        force_reindex: Annotated[bool, Form()] = False,
    ):
        try:
            parsed = BatchIds.model_validate({"ids": json.loads(ids)}).ids
        except (ValueError, ValidationError):
            raise HTTPException(422, "invalid_ids")
        if (
            len(parsed) != len(files)
            or len(files) > settings.max_batch
            or len(set(parsed)) != len(parsed)
        ):
            raise HTTPException(422, "batch_size_or_duplicate_ids")
        for id in parsed:
            valid_id(id)
        opt = options(configuration)
        results = []
        for id, file in zip(parsed, files):
            try:
                results.append(
                    svc.submit(
                        tenant(request),
                        id,
                        file.file,
                        file.filename,
                        opt,
                        force_reindex=force_reindex,
                        admission=request.state.admission,
                    )
                )
            except Conflict:
                results.append({"media_id": id, "error": "index_changed"})
            except QueueFull:
                results.append({"media_id": id, "error": "queue_full"})
            except ValueError:
                results.append({"media_id": id, "error": "invalid_media"})
        return {"results": results}

    @app.get("/api/v1/management/reset-plan")
    def reset_plan(request: Request):
        return svc.store.reset_plan(tenant(request))

    @app.post("/api/v1/management/reset")
    def reset(request: Request, body: ResetIndex):
        return svc.store.reset(
            tenant(request),
            body.revision,
            body.plan_token,
            body.confirmation,
            body.clear_exclusions,
        )

    @app.post("/api/v1/management/delete-selected")
    def delete_selected(request: Request, body: SelectedMedia):
        return {"deleted": svc.store.delete_batch(tenant(request), body.ids)}

    @app.post("/api/v1/management/clear-previews")
    def clear_previews(request: Request, body: ClearPreviews):
        return {"cleared": svc.store.clear_previews(tenant(request), body.ids)}

    @app.post("/api/v1/management/clear-finished-jobs")
    def clear_finished(request: Request, body: ClearJobs):
        return {"cleared": svc.store.clear_finished_jobs(tenant(request))}

    @app.post("/api/v1/live/recognize")
    def live_recognize(request: Request, file: Annotated[UploadFile, File()]):
        try:
            return svc.recognize_live(tenant(request), file.file)
        finally:
            # Multipart may have used a temporary file; close immediately.
            file.file.close()

    @app.post("/api/v1/media/batch")
    def batch(request: Request, body: BatchIds):
        for id in body.ids:
            valid_id(id)
        return {"results": svc.store.batch(tenant(request), body.ids)}

    @app.get("/api/v1/media/{id}")
    def media(request: Request, id: str):
        data = svc.store.get(tenant(request), id)
        body = dumps(data)
        tag = '"' + hashlib.sha256(body.encode()).hexdigest() + '"'
        headers = {"ETag": tag, "Cache-Control": "private, no-cache"}
        if request.headers.get("if-none-match") == tag:
            return Response(status_code=304, headers=headers)
        return Response(body, media_type="application/json", headers=headers)

    @app.get("/api/v1/gallery")
    def gallery(
        request: Request,
        after: Annotated[str, Query(max_length=160)] = "",
        limit: Annotated[int, Query(ge=1, le=12)] = 12,
        category: Annotated[str | None, Query(max_length=120)] = None,
        state: Literal["done", "pending", "running", "failed", "cancelled"] = "done",
    ):
        return svc.store.gallery(tenant(request), after, limit, category, state)

    @app.get("/api/v1/category-directory")
    def category_directory(
        request: Request,
        kind: Literal["all", "objects", "scenes", "materials", "context"] = "all",
        q: Annotated[str, Query(max_length=80)] = "",
        after: Annotated[str, Query(max_length=120)] = "",
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ):
        return svc.store.category_directory(tenant(request), kind, q, after, limit)

    @app.get("/api/v1/media/{id}/preview")
    def preview(request: Request, id: str):
        return Response(
            svc.store.preview(tenant(request), id),
            media_type="image/jpeg",
            headers={"Cache-Control": "private, no-store"},
        )

    @app.get(
        "/api/v1/media/{id}/export",
        response_class=Response,
        responses={200: {"content": {"application/json": {}, "text/csv": {}}}},
    )
    def export_media(request: Request, id: str, format: Literal["json", "csv"] = "json"):
        """Private metadata attachment; never returns original pixels."""
        data = svc.store.get(tenant(request), valid_id(id))
        return Response(
            dumps(data) if format == "json" else recognition_csv(data),
            media_type="application/json" if format == "json" else "text/csv",
            headers={
                "Cache-Control": "private, no-store",
                "Content-Disposition": f'attachment; filename="visual-result.{format}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/v1/media/{id}/correction-history")
    def correction_history(
        request: Request,
        id: str,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ):
        rows = svc.store.correction_log(tenant(request), id, after, limit)
        return {"results": rows, "next_cursor": rows[-1]["seq"] if len(rows) == limit else None}

    @app.get("/api/v1/media/{id}/object-intelligence")
    def object_intelligence(request: Request, id: str):
        return svc.store.object_intelligence(tenant(request), valid_id(id))

    @app.post("/api/v1/media/{id}/segments/{seq}")
    def segment(
        request: Request, id: str, seq: Annotated[int, Path(ge=0, le=100000)], body: SegmentRequest
    ):
        return svc.segment_object(tenant(request), valid_id(id), seq, body.generation)

    @app.post("/api/v1/search/objects")
    def similar_objects(request: Request, body: ObjectSearch):
        return svc.store.similar_objects(
            tenant(request),
            valid_id(body.media_id),
            body.seq,
            body.generation,
            body.limit,
            body.category_only,
        )

    @app.get("/api/v1/media/{id}/{kind}")
    def details(
        request: Request,
        id: str,
        kind: Literal[
            "objects", "scenes", "attributes", "activities", "events", "materials", "ocr", "caption"
        ],
    ):
        data = svc.store.get(tenant(request), id)
        if kind == "ocr":
            return {"ocr": data["ocr"]}
        if kind == "caption":
            return {
                "captions": svc.store.object_intelligence(tenant(request), id)["captions"],
                "status": "unverified_model_hypotheses",
            }
        k = "activity" if kind == "activities" else kind[:-1]
        rows = [p for p in data["predictions"] if p["kind"] == k]
        return {
            "results": rows,
            "corrections": [r for r in data["corrections"] if r["category"].startswith(k + ".")],
        }

    @app.delete("/api/v1/media/{id}", status_code=204)
    def delete(request: Request, id: str):
        svc.store.delete(tenant(request), id)
        return Response(status_code=204)

    @app.get("/api/v1/media")
    def media_category(
        request: Request,
        category: str | None = None,
        after: str = "",
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        minimum: Annotated[float, Query(ge=0, le=1)] = 0,
        state: Literal["pending", "running", "done", "cancelled", "failed"] | None = None,
    ):
        rows = (
            svc.store.by_category(tenant(request), category, after, limit, minimum)
            if category and state is None
            else svc.store.media_list(tenant(request), after, limit, state, category, minimum)
        )
        return {"results": rows, "next_cursor": rows[-1]["id"] if len(rows) == limit else None}

    @app.post("/api/v1/media/{id}/exclude")
    def exclude(request: Request, id: str, excluded: bool = True):
        svc.store.exclude(tenant(request), id, excluded)
        return {"excluded": excluded, "requires_resubmit": not excluded}

    @app.post("/api/v1/media/{id}/corrections")
    def correct(request: Request, id: str, body: Correction):
        if not re.fullmatch(r"[a-z]+(\.[a-z0-9_]+){1,4}", body.category):
            raise ValueError("Invalid category")
        if body.box and (
            any(not math.isfinite(x) or x < 0 or x > 1 for x in body.box)
            or body.box[0] >= body.box[2]
            or body.box[1] >= body.box[3]
        ):
            raise ValueError("Invalid box")
        svc.store.correct(tenant(request), id, body.category, body.action, {"box": body.box})
        return {"status": "saved"}

    @app.post("/api/v1/search")
    def search(request: Request, body: SearchRequest):
        try:
            vector = svc.engine.text_embedding(body.text)
        except Exception as e:
            raise HTTPException(503, "semantic_model_unavailable") from e
        if body.approximate and not any(
            (body.offset, body.category, body.keyword, body.after, body.before, body.min_confidence)
        ):
            hits = svc.ann.search(tenant(request), EMBEDDING_VERSION, vector, body.limit)
            if hits is not None:
                return {"results": hits, "mode": "approximate_ivf_exact_rerank"}
        return {
            "mode": "exact",
            "results": svc.store.search(
                tenant(request),
                vector,
                EMBEDDING_VERSION,
                body.limit,
                body.offset,
                body.category,
                body.min_confidence,
                body.keyword,
                utc(body.after),
                utc(body.before),
            ),
        }

    @app.post("/api/v1/search/similar")
    def similar(request: Request, body: SimilarRequest):
        t = tenant(request)
        vector = svc.store.vector(t, body.media_id, EMBEDDING_VERSION)
        return {
            "results": [
                r
                for r in svc.store.search(t, vector, EMBEDDING_VERSION, body.limit + 1)
                if r["id"] != body.media_id
            ][: body.limit]
        }

    @app.post("/api/v1/search/image")
    def search_image(
        request: Request,
        file: Annotated[UploadFile, File()],
        limit: Annotated[int, Form(ge=1, le=100)] = 20,
    ):
        data = file.file.read(settings.max_upload + 1)
        if len(data) > settings.max_upload:
            raise HTTPException(413, "request_too_large")
        image = image_rgb(data, settings.max_pixels)
        try:
            _, vector, _ = svc.engine.analyze_image(
                image, Options(objects=False, scenes=False, attributes=False, activities=False)
            )
        except Exception as e:
            raise HTTPException(503, "semantic_model_unavailable") from e
        return {"results": svc.store.search(tenant(request), vector, EMBEDDING_VERSION, limit)}

    def categories(request, prefix, after, limit):
        rows = svc.store.categories(tenant(request), prefix, after, limit)
        return {
            "results": [{"category": k, **CATEGORIES.get(k, {})} for k in rows],
            "next_cursor": rows[-1] if len(rows) == limit else None,
        }

    @app.get("/api/v1/objects")
    def objects(request: Request, after: str = "", limit: Annotated[int, Query(ge=1, le=100)] = 50):
        return categories(request, "object.", after, limit)

    @app.get("/api/v1/scenes")
    def scenes(request: Request, after: str = "", limit: Annotated[int, Query(ge=1, le=100)] = 50):
        return categories(request, "scene.", after, limit)

    @app.get("/api/v1/materials")
    def materials(
        request: Request, after: str = "", limit: Annotated[int, Query(ge=1, le=100)] = 50
    ):
        return categories(request, "material.", after, limit)

    @app.get("/api/v1/tags")
    def tags(request: Request, after: str = "", limit: Annotated[int, Query(ge=1, le=100)] = 50):
        return categories(request, "", after, limit)

    @app.get("/api/v1/jobs")
    def jobs(
        request: Request,
        after: str = "",
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        state: Literal["queued", "running", "done", "failed", "cancelled"] | None = None,
    ):
        rows = svc.store.jobs(tenant(request), after, limit, state)
        return {"results": rows, "next_cursor": rows[-1]["id"] if len(rows) == limit else None}

    @app.get("/api/v1/jobs/{id}")
    def job(request: Request, id: str):
        return svc.store.job(tenant(request), id)

    @app.post("/api/v1/jobs/{id}/cancel")
    def cancel(request: Request, id: str):
        return {"state": svc.store.cancel(tenant(request), id)}

    @app.get("/api/v1/sync/changes")
    def changes(
        request: Request,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ):
        changes = svc.store.changes(tenant(request), after, limit)
        return {"results": changes, "next_cursor": changes[-1]["seq"] if changes else after}

    @app.get("/api/v1/search/keyword")
    def keyword_search(
        request: Request,
        text: Annotated[str, Query(min_length=1, max_length=256)],
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ):
        return {
            "mode": "keyword",
            "results": svc.store.keyword_search(tenant(request), text, limit),
        }

    @app.get("/api/v1/overview")
    def overview(request: Request):
        return svc.store.overview(tenant(request))

    @app.get("/api/v1/settings")
    def settings_info(request: Request):
        from visual_core.engine import QUALITY

        return {
            "device": settings.device,
            "threads": settings.threads,
            "max_queue": settings.max_queue,
            "max_frames": settings.max_frames,
            "max_pixels": settings.max_pixels,
            "ocr_languages": settings.ocr_languages,
            "quality_mode": "automatic",
            "automatic_limits": QUALITY,
            "backend": "pytorch",
            "model_admin_enabled": bool(settings.admin_token),
        }

    @app.get("/api/v1/stats")
    def stats(request: Request):
        return svc.store.stats(tenant(request))

    @app.get("/metrics")
    def metrics(request: Request):
        stats = svc.store.stats(tenant(request))
        return Response(
            "\n".join(
                f'visual_{group}{{state="{state}"}} {count}'
                for group, states in stats.items()
                for state, count in states.items()
            )
            + "\n",
            media_type="text/plain",
        )

    return app
