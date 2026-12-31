"""Reusable service and bounded, single-process durable worker."""

import hashlib
import logging
import os
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from visual_core.config import Settings
from visual_core.engine import Engine, Options, resolve_specialization
from visual_core.store import Conflict, QueueFull, Store

log = logging.getLogger(__name__)

LIVE_FRAME_BYTES = 4 * 1024**2
LIVE_FRAME_PIXELS = 8_500_000


class WorkCancelled(Exception):
    """The job was deleted, replaced, cancelled or reset during processing."""


class LiveBusy(Exception):
    pass


class ModelAdminBusy(Exception):
    pass


class VisualService:
    def __init__(self, settings: Settings, engine=None):
        self.settings = settings
        self.settings.data.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.spool = (settings.data / "spool").resolve()
        self.spool.mkdir(exist_ok=True, mode=0o700)
        self.store = Store(settings.data / "visual.sqlite")
        os.chmod(self.store.path, 0o600)
        self.engine = engine or Engine(settings)
        from visual_core.ann import Snapshot

        self.ann = Snapshot(self.store, settings.data / "ann")
        self.stop_event = threading.Event()
        self.worker = None
        self.lockfile = None
        self.upload_slots = threading.BoundedSemaphore(settings.max_batch)
        self.live_slot = threading.BoundedSemaphore(1)
        self.segment_slot = threading.BoundedSemaphore(1)
        self.model_admin_lock = threading.Lock()
        self.model_admin_state = {"state": "idle"}

    def start(self):
        # Single owner avoids duplicate claims and concurrent crash recovery.
        import fcntl

        self.lockfile = (self.settings.data / "worker.lock").open("a")
        try:
            fcntl.flock(self.lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lockfile.close()
            raise RuntimeError("Another service owns this data directory")
        self.store.recover()
        # At startup there are no active uploads: recover unreferenced files.
        with self.store.connect() as c:
            paths = {r[0] for r in c.execute("SELECT path FROM jobs WHERE path IS NOT NULL")}
        for p in self.spool.glob("*.upload"):
            if str(p) not in paths:
                p.unlink(missing_ok=True)
        self.stop_event.clear()
        self.worker = threading.Thread(target=self._loop, name="visual-worker", daemon=True)
        self.worker.start()

    def stop(self):
        self.stop_event.set()
        if self.worker:
            self.worker.join()
        if self.lockfile:
            self.lockfile.close()

    def submit(
        self,
        tenant,
        id,
        source,
        filename,
        options=None,
        priority=0,
        captured=None,
        force_reindex=False,
        admission=None,
    ):
        options = resolve_specialization(self.settings.models, options or Options())
        from visual_core.store import valid_id

        valid_id(id)
        fence = self.store.upload_fence(tenant, id)
        if admission is not None and (fence[0] != admission[0] or fence[1] > admission[1]):
            raise Conflict("index_changed_during_upload")
        if not self.upload_slots.acquire(blocking=False):
            raise QueueFull()
        p = self.spool / (uuid.uuid4().hex + ".upload")
        consumed = False
        try:
            digest = hashlib.sha256()
            size = 0
            with p.open("xb") as f:
                os.chmod(p, 0o600)
                while chunk := source.read(1024 * 1024):
                    size += len(chunk)
                    if size > self.settings.max_upload:
                        raise ValueError("Upload exceeds limit")
                    digest.update(chunk)
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
            fd = os.open(self.spool, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            if not size:
                raise ValueError("Empty file")
            suffix = Path(filename or "").suffix.lower()
            pipeline = hashlib.sha256(
                (
                    options.pipeline()
                    + "|"
                    + suffix
                    + "|"
                    + str(self.settings.max_frames)
                    + "|"
                    + self.settings.ocr_languages
                    + "|generative-installed:"
                    + str(
                        (
                            self.settings.models / "Florence-2-base" / "visual-manifest.json"
                        ).is_file()
                    )
                    + "|extended-installed:"
                    + str(
                        (
                            self.settings.models / "grounding-dino-tiny" / "visual-manifest.json"
                        ).is_file()
                    )
                ).encode()
            ).hexdigest()
            result = self.store.submit(
                tenant,
                id,
                p,
                digest.hexdigest(),
                pipeline,
                asdict(options),
                Path(filename or "").suffix.lower(),
                self.settings.max_queue,
                priority,
                captured,
                display_name=Path(filename or "").name[:256],
                force_reindex=force_reindex,
                fence=fence,
            )
            consumed = result.pop("consumed")
            return result
        finally:
            if not consumed:
                p.unlink(missing_ok=True)
            self.upload_slots.release()

    def _safe_path(self, path):
        p = Path(path).resolve()
        if p.parent != self.spool or p.suffix != ".upload":
            raise ValueError("Invalid spool path")
        return p

    def _loop(self):
        while not self.stop_event.is_set():
            job = None
            try:
                # The worker is the only consumer, so cancellation cleanup cannot
                # remove a file currently being read by another worker.
                for id, path in self.store.cleanup_candidates():
                    self._safe_path(path).unlink(missing_ok=True)
                    self.store.clear_path(id)
                job = self.store.claim()
                if not job:
                    self.stop_event.wait(self.settings.poll)
                    continue
                self.process(job)
            except Exception:
                # Never emit exception contents, paths, OCR, IDs or user payload.
                log.error("worker operation failed")
                try:
                    self.store.recover()
                except Exception:
                    log.error("worker recovery deferred")
                self.stop_event.wait(1)

    def process(self, job):
        import json

        p = self._safe_path(job["path"])
        start = time.perf_counter()
        retry = True  # Retain staged data until the DB confirms a terminal outcome.
        try:
            saved = json.loads(job["options"])
            # Older queued jobs must retain their exact prior source policy.
            saved.setdefault("source_specialization", False)
            opt = Options(**saved)

            def report(stage, completed=0, planned=None, passes=None):
                if not self.store.progress(job, stage, completed, planned, passes):
                    raise WorkCancelled()

            if hasattr(self.engine, "analyze_with_progress"):
                result = self.engine.analyze_with_progress(p, job["suffix"], opt, report)
            else:
                report("analysis")
                result = self.engine.analyze(p, job["suffix"], opt)
            self.store.complete(job, result, time.perf_counter() - start)
            retry = False
        except WorkCancelled:
            retry = False
        except Exception as e:
            # Retry transient failures only; corrupt and unsupported inputs are final.
            from PIL import UnidentifiedImageError

            permanent = isinstance(e, (ValueError, UnidentifiedImageError)) or not p.exists()
            retry = self.store.fail(
                job,
                "invalid_media" if permanent else "inference_failed",
                1 if permanent else self.settings.max_attempts,
            )
        finally:
            if not retry:
                p.unlink(missing_ok=True)

    def recognize_live(self, tenant, source):
        """One ephemeral image at a time; no database, spool, preview or original."""
        if not self.live_slot.acquire(blocking=False):
            raise LiveBusy()
        try:
            # Give durable jobs precedence. A race with a newly submitted job
            # can delay it by at most one frame; Engine serializes all inference.
            with self.store.connect() as c:
                if c.execute(
                    "SELECT 1 FROM jobs WHERE state IN ('queued','running') LIMIT 1"
                ).fetchone():
                    raise LiveBusy()
            limit = min(self.settings.max_upload, LIVE_FRAME_BYTES)
            data = source.read(limit + 1)
            if not data or len(data) > limit:
                raise ValueError("Invalid live frame size")
            from PIL import Image, UnidentifiedImageError

            from visual_core.media import image_rgb

            try:
                image = image_rgb(data, min(self.settings.max_pixels, LIVE_FRAME_PIXELS))
            except (
                UnidentifiedImageError,
                OSError,
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
            ) as exc:
                raise ValueError("Invalid live frame") from exc
            opts = Options(detect_people=False, retain_preview=False, embeddings=False)
            started = time.perf_counter()
            if hasattr(self.engine, "analyze_live"):
                result = self.engine.analyze_live(image, opts)
            else:
                rows, _, ocr = self.engine.analyze_image(image, opts)
                result = {"predictions": rows, "ocr": ocr, "analysis": {}}
            return {
                **result,
                "elapsed_seconds": time.perf_counter() - started,
                "size": list(image.size),
                "retained": False,
                "quality_mode": "automatic",
            }
        finally:
            self.live_slot.release()

    def segment_object(self, tenant, id, seq, generation):
        if not self.segment_slot.acquire(blocking=False):
            raise LiveBusy()
        try:
            preview, box, mask = self.store.segment_input(tenant, id, seq, generation)
            if mask is None:
                if not self.engine.model_present("segmentation"):
                    raise ValueError("Segmentation model unavailable")
                from visual_core.media import image_rgb

                image = image_rgb(preview, 1024 * 1024)
                try:
                    mask = self.engine.segment(image, box)
                finally:
                    image.close()
                self.store.save_segment(tenant, id, seq, generation, preview, mask)
            return {"mask": mask}
        finally:
            self.segment_slot.release()

    def model_operation_status(self):
        with self.model_admin_lock:
            return dict(self.model_admin_state)

    def start_model_operation(self, key, action):
        """One process-local pinned admin operation; no arbitrary model URLs,
        code, overwrites of installed weights or deletions of loaded models.
        """
        from visual_core.model_registry import MODELS, ensure, verify

        if key not in MODELS or action not in {"verify", "ensure"}:
            raise ValueError("Unsupported model operation")
        with self.model_admin_lock:
            if self.model_admin_state["state"] in {"verifying", "downloading"}:
                raise ModelAdminBusy()
            manifest = self.settings.models / MODELS[key][0].split("/")[-1] / "visual-manifest.json"
            present = manifest.is_file()
            if action == "ensure" and not present and key in getattr(self.engine, "models", {}):
                raise ValueError("Loaded model requires offline maintenance")
            state = "verifying" if action == "verify" or present else "downloading"
            self.model_admin_state = {
                "state": state,
                "model": key,
                "action": action,
                "started": time.time(),
            }
            initial = dict(self.model_admin_state)

        def run():
            try:
                if action == "verify":
                    verify(self.settings.models, key)
                else:
                    # Missing only; existing tampered manifests fail verification.
                    ensure(self.settings.models, key)
                outcome = {"state": "done", "verified": True}
            except Exception:
                # Model/provider exceptions may contain local paths; don't put
                # their contents in tenant or administrator responses.
                outcome = {
                    "state": "failed",
                    "verified": False,
                    "error": "model_unavailable_or_invalid",
                }
            with self.model_admin_lock:
                self.model_admin_state.update(outcome, finished=time.time())

        threading.Thread(target=run, name="visual-model-maintenance", daemon=True).start()
        return initial
