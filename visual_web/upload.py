"""Prepare bounded uploads without retaining extra copies of source bytes."""

import hashlib
import json

# Frontend submission guard in addition to the API's per-file and count
# limits. Streamlit may already have buffered selected source files.
MAX_BATCH_BYTES = 256 * 1024**2


def prepare_uploads(files, configuration, *, max_batch, max_upload_bytes):
    """Return unique multipart entries and the original selection's errors.

    Stable IDs match the previous single-image workflow. Identical bytes with
    identical configuration are one indexed image, not separate duplicate jobs.
    """
    if len(files) > max_batch:
        raise ValueError(f"Select at most {max_batch} files per request.")
    if len(files) > 1 and sum(file.size for file in files) > MAX_BATCH_BYTES:
        raise ValueError("Selected batch exceeds the frontend's 256 MiB submission limit.")
    config = json.dumps(configuration, sort_keys=True)
    suffix = hashlib.sha256(config.encode()).hexdigest()[:12]
    entries, omitted, seen = [], [], set()
    for number, file in enumerate(files, 1):
        if not 0 < file.size <= max_upload_bytes:
            omitted.append({"item": number, "error": "empty_or_too_large"})
            continue
        digest = hashlib.sha256(file.getbuffer()).hexdigest()[:32]
        media_id = "web-" + digest + "-" + suffix
        if media_id in seen:
            omitted.append({"item": number, "error": "duplicate_input"})
            continue
        seen.add(media_id)
        file.seek(0)
        entries.append((number, media_id, file))
    return entries, omitted


def submit_uploads(api, entries, configuration):
    """Use one batch request where supported; preserve item-level outcomes."""
    if not entries:
        return []
    if len(entries) == 1:
        number, media_id, file = entries[0]
        row = api.post(
            "analyze",
            files={"file": (file.name, file, file.type or "application/octet-stream")},
            data={"media_id": media_id, "configuration": json.dumps(configuration)},
        )
        return [dict(row, item=number)]
    files = [
        ("files", (file.name, file, file.type or "application/octet-stream"))
        for _, _, file in entries
    ]
    reply = api.post(
        "analyze/batch",
        files=files,
        data={
            "ids": json.dumps([media_id for _, media_id, _ in entries]),
            "configuration": json.dumps(configuration),
        },
    )
    rows = reply.get("results", [])
    expected = {media_id for _, media_id, _ in entries}
    by_id = {}
    for row in rows:
        if isinstance(row, dict) and row.get("media_id") in expected:
            # Treat a duplicated response as indeterminate rather than showing
            # an accidentally stale or different result.
            media_id = row["media_id"]
            by_id[media_id] = (
                {"media_id": media_id, "error": "invalid_batch_response"}
                if media_id in by_id
                else row
            )
    return [
        dict(
            by_id.get(media_id, {"media_id": media_id, "error": "missing_batch_result"}),
            item=number,
        )
        for number, media_id, _ in entries
    ]
