# HTTP and library API

Swagger UI at /docs; OpenAPI at /openapi.json. Health endpoints are public and
contain no user or media data. All /api/v1 and /metrics endpoints use
`Authorization: Bearer <tenant-secret>`; fixed server-side tenant identity.
Never accept a token supplied by an untrusted frontend as proof of Nextcloud ACL.

| Method and route | Purpose |
|---|---|
| GET /health, /ready | liveness; readiness checks manifest presence and worker |
| GET /api/v1/info, /capabilities, /models, /models/status | feature/model information |
| POST /api/v1/analyze | multipart file, media_id, optional configuration JSON, priority, captured |
| POST /api/v1/analyze/batch | multipart files, JSON ids array, configuration |
| GET /api/v1/media/{id} | recognition, OCR, processing state, corrections, ETag |
| GET /api/v1/media/{id}/objects, /scenes, /attributes, /activities, /events, /ocr | filtered output |
| POST /api/v1/media/batch | metadata for up to 1000 IDs (missing/unauthorized -> null) |
| GET /api/v1/media?category=... | category member page, after cursor, limit, minimum |
| DELETE /api/v1/media/{id} | delete recognition and cancel current work |
| POST /api/v1/media/{id}/corrections | confirm/reject category, optional correction box |
| POST /api/v1/media/{id}/exclude?excluded=true | exclude and clear recognition; false unblocks new submission |
| POST /api/v1/search | multilingual text, optional keyword, category, min_confidence, dates, limit, offset, approximate |
| POST /api/v1/search/similar | media_id, limit |
| POST /api/v1/search/image | multipart image example, limit |
| GET /api/v1/objects, /scenes, /tags | indexed category directory |
| GET /api/v1/jobs, /jobs/{id}, POST /jobs/{id}/cancel | durable processing |
| GET /api/v1/sync/changes?after=0 | incremental tenant-scoped cursor; upsert/delete |
| GET /api/v1/stats, /metrics | tenant-scoped counters |
| GET /api/v1/media/{id}/caption | explicit 501; captioning not implemented |

## Options
`configuration={"objects":true,"scenes":true,"attributes":true,
"activities":true,"events":false,"embeddings":true,"ocr":false}`.
The automatic pipeline is the only quality mode. Legacy profile values are
accepted and normalized to automatic, including for stored job replay. Curated
and image-conditioned localized object candidates have boxes; semantic and
material hypotheses have no boxes. No object is emitted merely from concept ranking.
Scores are model outputs, **not calibrated probabilities**. Uncertain flag
marks low-score and inherently ambiguous event/activity candidates. Video results
include sampled timestamps and mean normalized embeddings. Consumer may group
object instances by category and timestamp; do not treat counts as tracked
unique objects across video frames.

202 accepted means queued or compatible previous result reused, not successful
inference. Poll job state; errors are redacted; queue full -> 429 with Retry-After.
Media IDs are stable caller IDs (letters, digits, dot, underscore, colon, @ or
hyphen, max 160). Same ID and same compatible input is idempotent.
Missing or other-tenant IDs return 404. Batch analyze reports item-level
errors; it is not an all-or-nothing transaction. Exact search pagination is
bounded offset, category and sync use cursors. Keyword is a conjunctive filter
on OCR/category text, not an independently weighted ranking. Approximate
search only for unfiltered queries with offset zero, otherwise exact.

## Python
```python
from visual_core.config import Settings
from visual_core.engine import Options
from visual_service.service import VisualService

s = VisualService(Settings.from_env())
s.start()
try:
    with open("photo.jpg", "rb") as f:
        print(s.submit("local", "file-123", f, "photo.jpg", Options()))
    print(s.store.get("local", "file-123"))
finally:
    s.stop()
```
Python in-process consumers are trusted server-side code, not arbitrary clients.

Scene rows include score_type=relative_taxonomy_softmax, raw_score and rank;
a top-1 margin under 1.5 or weak raw evidence leaves it uncertain. Additional
scene candidates are uncertain alternatives, not confirmed co-occurrence.
Detector scores and scene ranking scores should not be compared as calibrated
probabilities. The incremental cursor is tenant-local, preventing exposure
of other tenants' activity through sequence gaps.

## Revision 2 additions

Analyze options: detector (detector / detector_fast / detector_v2), tiling
(auto/off/on), tile_size (128–2048), tile_budget (1–16), tile_overlap (0–.5),
object_threshold (.05–.99 or null for automatic default), custom_labels (at most
16 short strings), retain_preview (false by default). Detection boxes remain
normalized xyxy; source, tile, sources and edge_truncated annotate localization.

- GET /api/v1/media?after=&limit=12&state=done: tenant scoped general keyset page.
- GET /api/v1/media/{id}/preview: opt-in JPEG, no-store, 404 if absent/foreign.
- GET /api/v1/media/{id}/correction-history?after=0&limit=50
- GET /api/v1/search/keyword?text=dog&limit=20: keyword/OCR/category aliases without model load.
- GET /api/v1/overview: counts, bounded category list and bounded duration sample.
- GET /api/v1/settings: safe nonsecret runtime limits.

SQLite schema 4 is additive. Existing results have no preview; resubmit with
retain_preview enabled to create one. Older binaries reject schema 4; back up
the SQLite database and spool before upgrade if rollback is required.

## Automatic broad recognition

- `extended_vocabulary`: auto (default), required (fail if missing) or off
  for explicit diagnostics; `extended_budget` 1–12, default eleven;
  `extended_threshold` .10–.95, default .30 (uncalibrated raw score).
- `detect_people`: true for backwards-compatible API callers, false by default
  in the web app. Generic person proposals may guide accessory-region sampling.
  No face detection or face/identity embeddings.
- `/api/v1/materials` and `/api/v1/media/{id}/materials` provide material hypotheses.
  They are unlocalized and uncertain. Grounded material hypotheses reference
  their source object category; they are not independent physical assessments.
- Per-frame `analysis.extended_vocabulary` records status, actual passes, groups,
  proposal scores, warnings and detections. No silently missing model.
- Old profile values map to the same pipeline and hash. Taxonomy version 2 and
  pipeline revision 5 invalidate old analysis on resubmission; embeddings retain
  their version and existing databases remain usable. Model installation status
  affects cache compatibility. No automatic wholesale reindex.
