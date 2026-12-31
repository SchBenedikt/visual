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
from visual_core.engine import Engine, Options
from visual_core.store import QueueFull, Store

log = logging.getLogger(__name__)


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

    def submit(self, tenant, id, source, filename, options=None, priority=0, captured=None):
        options = options or Options()
        from visual_core.store import valid_id

        valid_id(id)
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
            result = self.engine.analyze(p, job["suffix"], Options(**json.loads(job["options"])))
            self.store.complete(job, result, time.perf_counter() - start)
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
