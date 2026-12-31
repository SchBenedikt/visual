"""Small bounded HTTP indexing client. Explicit caller-selected input files only."""

import hashlib
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlparse

import httpx

SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".heic",
    ".heif",
    ".avif",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
}


def open_client(url):
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid service URL")
    if parsed.scheme == "http" and parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Remote Visual requires HTTPS")
    token = os.environ.get("VISUAL_CLIENT_TOKEN")
    if not token:
        raise ValueError("Configure VISUAL_CLIENT_TOKEN")
    return httpx.Client(
        base_url=url.rstrip("/"),
        headers={"Authorization": "Bearer " + token},
        timeout=120,
        follow_redirects=False,
    )


def media_paths(root):
    root = root.resolve(strict=True)
    if root.is_file():
        if root.suffix.lower() not in SUFFIXES:
            raise ValueError("Unsupported extension")
        yield root, root.name
        return
    for parent, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(parent) / d).is_symlink())
        for name in sorted(files):
            path = Path(parent) / name
            if not path.is_symlink() and path.is_file() and path.suffix.lower() in SUFFIXES:
                yield path, str(path.relative_to(root))


def index(client, root, profile="automatic", batch_size=16, force_reindex=False):
    capabilities = client.get("/api/v1/capabilities")
    capabilities.raise_for_status()
    batch_size = min(batch_size, capabilities.json()["max_batch"])
    if batch_size < 1:
        raise ValueError("Invalid batch size")
    pending = []

    def send(paths):
        attempts = 0
        while paths:
            with ExitStack() as stack:
                ids = [id for _, id in paths]
                files = [
                    (
                        "files",
                        (p.name, stack.enter_context(p.open("rb")), "application/octet-stream"),
                    )
                    for p, id in paths
                ]
                response = client.post(
                    "/api/v1/analyze/batch",
                    files=files,
                    data={
                        "ids": json.dumps(ids),
                        "configuration": json.dumps({"profile": profile}),
                        "force_reindex": "true" if force_reindex else "false",
                    },
                )
            if response.status_code == 429:
                remaining = paths
            else:
                response.raise_for_status()
                result = response.json()["results"]
                remaining_ids = {r["media_id"] for r in result if r.get("error") == "queue_full"}
                for row in result:
                    if row["media_id"] not in remaining_ids:
                        print(json.dumps(row), flush=True)
                remaining = [p for p in paths if p[1] in remaining_ids]
            if not remaining:
                return
            paths = remaining
            attempts += 1
            if attempts >= 20:
                raise RuntimeError("Queue still full; resume the same directory safely")
            time.sleep(min(10, attempts))

    for path, relative in media_paths(root):
        # IDs stable for a selected directory. Separate source namespaces
        # deliberately prevent collision across different index roots.
        key = hashlib.sha256((str(root.resolve()) + "\0" + relative).encode()).hexdigest()
        pending.append((path, key))
        if len(pending) >= batch_size:
            send(pending)
            pending = []
    if pending:
        send(pending)
