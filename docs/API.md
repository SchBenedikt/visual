# HTTP and library API

Swagger UI at /docs; OpenAPI at /openapi.json. Its Authorize dialog documents the tenant bearer scheme and the additional model-admin header. Health endpoints are public and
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
| GET /api/v1/media/{id}/export?format=json or csv | private result attachment (stored metadata, never originals) |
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
| GET /api/v1/media/{id}/caption | unverified Florence object proposals (not a verified caption) |
| GET /api/v1/media/{id}/object-intelligence | generation, localized object regions, geometry relations, generated hypotheses |
| POST /api/v1/media/{id}/segments/{seq} | selected SAM 2.1 mask on retained preview, requires generation |
| POST /api/v1/search/objects | region similarity; media_id, seq, generation, limit 1–12, category_only |

## Batch analysis and portable exports

Submit multiple files (bounded by `max_batch` and per-file
`max_upload_bytes` from capabilities) with corresponding stable unique IDs
in order. All entries use one recognition configuration.

```bash
curl -H "Authorization: Bearer $TOKEN" \
  -F 'files=@first.jpg' -F 'files=@second.png' \
  -F 'ids=["photo-1","photo-2"]' \
  -F 'configuration={"retain_preview":true,"ocr":true}' \
  http://127.0.0.1:8080/api/v1/analyze/batch
curl -H "Authorization: Bearer $TOKEN" \
  'http://127.0.0.1:8080/api/v1/media/photo-1/export?format=csv' \
  -o visual-result.csv
```

A batch request may return mixed results: each accepted entry reports a job ID
or reused result, and rejected entries report their media ID and a redacted
error. Retry rejected entries explicitly; do not assume that a 202 means the
entire batch succeeded. Duplicate IDs in one request are rejected before
admission. Poll accepted job IDs separately.

The JSON export is identical to the existing media metadata representation.
CSV has a documented header and one row per indexed prediction or OCR word:
`media_id,row_type,kind,category,label,timestamp_seconds,raw_model_score,score_type,evidence_level,uncertain,x_min_normalized,y_min_normalized,x_max_normalized,y_max_normalized,model,revision,ocr_text,ocr_raw_confidence`.
Absent values and unlocalized concepts have empty box fields. Uncalibrated
scores are explicitly labeled raw; CSV textual fields beginning with formula
syntax are escaped as literal spreadsheet text. Full nested metadata (including any unconfirmed OCR hypotheses) remains
in JSON; masks, geometric relationships and caption proposals remain available
through object-intelligence, and dimension-matched masks are generated
explicitly via the segment route. Exports are tenant-scoped attachments,
`private, no-store`, and never include original photograph bytes. The browser
draws annotated JPEG previews from a retained preview and chosen frame overlays,
not from fabricated full-resolution originals.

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

The earlier schema-4 migration was additive. Older results may lack previews; resubmit with
retain_preview enabled to create one. Older binaries reject newer schema revisions; back up
the SQLite database and spool before upgrade if rollback is required.

## Automatic broad recognition

- `extended_vocabulary`: auto (default), required (fail if missing) or off
  for explicit diagnostics; `extended_budget` 1–12, default twelve;
  `extended_threshold` .10–.95, default .30 (uncalibrated raw score).
- `detect_people`: true for backwards-compatible API callers, false by default
  in the web app. Generic person proposals may guide accessory-region sampling.
  No face detection or face/identity embeddings.
- `/api/v1/materials` and `/api/v1/media/{id}/materials` provide material hypotheses.
  They are unlocalized and uncertain. Grounded material hypotheses reference
  their source object category; they are not independent physical assessments.
- Per-frame `analysis.extended_vocabulary` records status, actual passes, groups,
  proposal scores, warnings and detections. No silently missing model.
- Old profile values map to the same pipeline and hash. Taxonomy version 3 and
  pipeline revision 6 invalidate old analysis on resubmission; embeddings retain
  their version and existing databases remain usable. Model installation status
  affects cache compatibility. No automatic wholesale reindex.

## Tenant index management, reindex and job progress (schema 5)

All operations below are scoped to the authenticated tenant; no tenant name,
filesystem path or external source URL can be supplied. Existing endpoints
remain compatible. Migration from schema 4 is additive; back up the SQLite
database and pending spool before upgrade. Older versions do not support
schema 5.

| Endpoint | Body / behavior |
| --- | --- |
| GET /api/v1/management/reset-plan | Affected media, preview, correction/history, exclusion and job counts; current revision and plan token |
| POST /api/v1/management/reset | `{"revision":123,"plan_token":"<from plan>","confirmation":"RESET INDEX","clear_exclusions":false}`; stale plan returns 409 |
| POST /api/v1/management/delete-selected | `{"ids":["media-1","media-2"],"confirmation":"DELETE SELECTED"}`; 1–100 unique IDs, all-or-nothing |
| POST /api/v1/management/clear-previews | `{"confirmation":"CLEAR PREVIEWS","ids":["media-1"]}`; omit IDs to clear all currently retained previews of this tenant |
| POST /api/v1/management/clear-finished-jobs | `{"confirmation":"CLEAR FINISHED JOBS"}`; only terminal jobs whose staging paths are already cleared |
| POST /api/v1/analyze and /analyze/batch | Optional multipart `force_reindex=true`; bypasses idempotent and duplicate cache reuse with the same original hash |
| GET /api/v1/jobs/{id}, /api/v1/jobs | `progress` now includes actual stage, completed sampled frames, planned sample slots when known, completed detector passes, start/update time and elapsed seconds; list supports state filter |
| POST /api/v1/live/recognize | Multipart `file` only; authenticated one-frame ephemeral automatic recognition, returns predictions/analysis and latency; no index update |

Reset generates contiguous tenant-local delete events and preserves the
incremental sync cursor. It invalidates stale searchable snapshots without
deleting other tenants' data or the shared model cache. It clears job
history and active generation ownership; the single worker removes internal
retired source staging files only after current model work can no longer use
them. Queued or executing uploads admitted before reset/deletion cannot
silently resurrect a deleted index. Exclusions remain unless explicitly
cleared. SQLite WAL, filesystem/snapshot artifacts and backups are not
securely erased by logical reset; administrators must manage their retention.

Force reindex needs the exact original bytes, not a stored preview. Existing
original hash is checked to prevent accidental substitution; use ordinary
ingestion with an updated source intentionally when needed. Corrections and
their history survive reindex; previously indexed predictions are replaced
when a new analysis is queued. A failed or cancelled job can be resubmitted
from the original source. Terminal originals are never retained for retry.

Progress is based on actual model/decoder milestones, not estimated
percentages. Video may skip duplicate/undecodable samples; planned slots
are a bound for that video rather than a promise to produce that many unique
frames. Cancellation is cooperative at stage/pass boundaries; native
inference already running is not preempted. Terminal status cannot be
published by a stale generation.

Live recognition accepts an encoded image up to the lower of configured
upload limit and 4 MiB, decoded up to the lower of configured pixel limit
and 8.5 million pixels. There is one live frame in flight globally; queued
or running durable jobs take precedence (429 Retry-After). Frames are not
written to indexed media or the staging spool. Multipart temporaries are
closed, and the request-scoped decoded image is discarded. The response is
private/no-store. The browser camera mode is explicit manual samples, not
continuously streamed video, with the same automatic recognition quality.

## Visual-first gallery and model administration

- GET /api/v1/gallery?category=object.accessory.sunglasses&after=&limit=12
  returns a tenant-only keyset page with an exact `total`, `next_cursor`,
  bounded inline `preview_base64` JPEGs and actual selected-category
  normalized `boxes` for the retained first frame. `localized_total` counts
  all selected-category model boxes across sampled frames; `preview_box_count`
  counts matching first-frame boxes (at most 128 returned, truncation
  explicitly indicated). Missing previews, corrected categories and
  image-level tags are results too, without fabricated locations.
- GET /api/v1/gallery?state=done&after=&limit=12 returns general visual
  library pages without unrelated object overlays.
- GET /api/v1/category-directory?kind=objects&q=sunglasses&after=&limit=50
  returns English category labels and exact media counts, with bounded search
  and pagination. Kinds: objects, scenes, materials, context, all.
- Raw model score type, source(s), truncation and actual competing labels
  are preserved. No rescaling to confidence percentages or probability.
- Optional deployment admin: configure `VISUAL_ADMIN_TOKEN` to a separate
  unique secret of at least 32 characters, distinct from tenant tokens.
  GET/POST /api/v1/admin/models/operation require both an ordinary tenant bearer
  token and `X-Visual-Admin-Token`. POST body:
  `{"model":"open_vocabulary","action":"verify"}` or `"action":"ensure"`.
  One process-local operation at a time (409 when busy). Ensure downloads only
  missing fixed pinned checkpoints; existing invalid manifest verification
  fails closed rather than silently replacing weights. No arbitrary URLs,
  model deletion, loaded-model overwrite or global configuration edits.
  Status is process-local, not a durable job; a backend restart may interrupt
  a download. Normal inference never contacts a model provider.


## Object-level intelligence (schema 6)

New indexing options `generative` and `region_embeddings` default to true.
The default pipeline uses Florence-2 when installed and the independent crop
contrast assessment. Missing Florence is explicit in per-frame metadata;
`visual ensure-models` installs the default pinned checkpoints. `generative`
proposals are unverified, independently grounded boxes only count as localized
objects. `supporting_models` names actual distinct local models. `evidence_level`
is `cross_detector`, `crop_supported`, `candidate`, `contradicted`, or
`not_assessed`; `crop_evidence` contains model/revision, raw cosine similarity,
raw margin and top alternative. Scores are not calibrated and no score is
inflated. Provisional predictions remain available via the existing routes.

`object-intelligence` returns up to 512 localized rows and an explicit truncation
flag, current generation, up to 128 bounded geometric image-plane relations,
and generated concept hypotheses. Region sequence IDs are stable only within
that generation. `POST segments/{seq}` accepts `{"generation":"..."}` and
returns a genuine mask (width, height, alternating row-major background and
foreground run counts beginning with background, source, model, revision,
predicted quality). This is first-frame **retained preview resolution**, not
original pixels; absent preview or wrong timestamp fails. Each media record
can store at most 16 masks, each at most 1,048,576 pixels and 100,000 runs.
Only one segmentation operation is admitted at a time; it shares serialized
model inference. No image upload is required, and no new original is retained.

`POST search/objects` uses the caller's actual stored crop embedding, returns
12 or fewer exact cosine-similarity matches, optional same-category filter,
real box and frame timestamp, and a private base64 preview only when that
frame was retained. It does not expose raw embeddings. Other tenants, rejected
categories, deleted or reset generations cannot enter the results. Search is
bounded-memory linear exact retrieval over tenant region vectors; large-scale
object ANN is not yet implemented. Delete/reset/reindex invalidates regions and
masks; clearing previews invalidates masks; in-flight segmentation commits
only if generation and exact retained preview still match. Region embeddings
are derived data retained even without previews and removed with media index
reset/delete; no person-box region embeddings are generated.


## Automatic source specialization

The default analysis configuration uses source specialization when both pinned
Grounding DINO Tiny and native OWLv2 Base ensemble manifests are available.
The resolved internal policy is frozen at admission, included in the pipeline
fingerprint (revision 8) and persisted with the job. Queued legacy jobs lacking
the field keep the prior baseline path; missing OWL at new admission is a visible
compatible fallback. If an already-frozen specialization loses a required
manifest or verification fails, the job fails explicitly rather than publishing
a different result under its old fingerprint. Existing explicit alternate primary
detectors, `extended_threshold`, `extended_budget`, `extended_vocabulary=off`,
and `objects=false` preserve their prior configuration behavior. There is no
new public speed/accuracy profile or client-controlled internal policy.

Strict source specialization retains exactly the closed COCO baseline localized
rows (including DINO closed rows), original raw geometry/scores/model/revision,
and explicit custom-label requests. Native OWLv2 jointly compares the fixed
existing closed and curated/dynamic vocabulary; its broad branch also uses
existing independent Florence-proposal grounding. Novel closed OWLv2 proposals
are not emitted as additional objects because a development test regressed
precision. The broad branch's actual non-COCO localized rows are emitted; no
score scaling. `score_type=owlv2_raw_score` is distinct from DINO/RT-DETR raw
scores, `objectness_raw` is separate uncalibrated model evidence. Do not compare
these as probability estimates. Crop evidence and region embeddings are computed
with bounded budgets for each branch and remapped to final selected sequence IDs.

`analysis.frames[i].source_specialization` (or `analysis.source_specialization`
for the ephemeral live snapshot) reports applied/fallback state, actual native
OWL pass and query counts, selected closed/broad counts, disabled novel closed
admissions, and up to 512 unselected alternate-source diagnostic predictions
per frame with explicit count/truncation. These actual alternate localized rows
are not indexed as confirmed objects, not normal category members or region
search entries; the authenticated detail UI can inspect their raw boxes and
scores separately. No image bytes, embeddings or caption text are duplicated
in the diagnostic projection. Existing result, correction, masks, deletion,
reset, search and tenant API behavior remain compatible. The model/status and
capabilities endpoints expose the active source availability/policy, and model
admin can explicitly install/verify `open_vocabulary_owl` through the same pinned
administrator-only mechanism. No database schema change or external inference.
