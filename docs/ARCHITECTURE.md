# Architecture

The baseline inspected was Face main at
[`a255674227416d2dd059e0fc86d14dc8c6cceec7`](https://github.com/SchBenedikt/face/tree/a255674227416d2dd059e0fc86d14dc8c6cceec7).
Its Python library (`face_core`), embeddable `face_service`, optional FastAPI
service, settings and model registry, model-integrity checks, local inference,
ChromaDB/SQLite sidecar indexing, tests, Compose, benchmarks and documentation
provide the conventions. Visual follows the same core/service split without
copying a facial identity pipeline into general classification. Face's Streamlit
UI and person/prototype clustering are intentionally absent; consumers own UI
and access policies. Face's metadata-sidecar indexing motivated avoiding scans
for normal lookup/batch/category APIs.

```
authorized upload -> byte limit / SHA-256 -> per-tenant spool and durable jobs
       -> bounded single worker -> safe decode (Pillow / FFmpeg)
       -> RT-DETR + SigLIP 2 + optional OCR
       -> SQLite atomic commit of prediction/embedding/metadata
       -> indexed categories and keyword FTS
       -> tenant-scoped API / sync cursor / corrections
       -> optional immutable FAISS snapshot + exact candidate reranking
```

## Correctness invariants

- Every tenant is selected from a bearer token configured by the administrator;
  client input never selects an arbitrary tenant. Composite DB keys include
  tenant. Same bytes across tenants never reuse data. The worker stores a
  generation UUID and may only finalize a currently running job whose current
  media generation still matches, in one write transaction.
- Cancellation, deletion or replacement invalidate stale work immediately.
  Interrupted process startup recovers running jobs only; active upload files
  are left in the spool until terminal processing. Backpressure limits queued
  work; one worker owns the directory using a process lock.
- A hash plus pipeline fingerprint provides reuse of results; model revisions,
  taxonomy, options, suffix, OCR language and video sampling limit are included.
  User feedback is separate from machine output, and duplicate reuse copies only
  machine output, not another media record's correction.
- Embeddings are stored in version-separated normalized float32 blobs. Exact
  search uses bounded batches; FAISS optional approximate candidates are exact
  reranked from tenant-scoped SQLite. Index snapshots include tenant, model
  version and change cursor; stale snapshots cannot supersede authoritative data.
- SQLite WAL, explicit transactions, composite keys, FTS5 and transactional
  category membership/count indexes. Schema version 3 migrates the initial
  layout and adds indexed category membership. Backup uses SQLite's backup API.

## Trade-offs

SQLite simplifies a homelab deployment but is not a distributed database.
One-process worker design favors reliability rather than maximum multi-GPU
throughput. The exact vector baseline is O(n); ANN is opt-in and must be rebuilt
after changes, with exact fallback. A continuously updated ANN engine and
PostgreSQL/pgvector or Qdrant may be preferable for active multi-million-item
deployments. Vector indexing is not a substitute for media-specific ACL checks.

## Automatic understanding stage (taxonomy 3 / pipeline 6)

1. SigLIP computes one global image vector and ranks a bounded concept catalog;
   the same vector is reused for semantic tagging and retrieval.
2. RT-DETR obtains closed-set objects and region geometry. Adaptive, bounded
   overlapping tiles improve detail. Generic person rectangles can guide
   small-accessory analysis; they are optionally excluded from output.
3. Grounding DINO runs curated groups, image-conditioned candidate phrases,
   focused wearables and bounded spatial crops. Literal synonyms share IDs;
   unknown concatenated phrases are dropped rather than guessed.
4. Class-aware NMS, edge handling and narrow incompatible-label suppression
   merge candidates. Raw scores are never averaged across models.
5. Image-level scene/material/attribute hypotheses and OCR are distinct from
   entity boxes. Embedding dimension/model and SQLite schema are unchanged.

The Face-aligned organization is `visual_core` (models, geometry, taxonomy, store),
`visual_service` (service, API, client, CLI) and `visual_web` (independent UI),
with `scripts/setup.sh`, `scripts/start.sh`, `make check`, separate deployment and
English documentation. Face owns identity analysis. Link indexes via a shared
caller-controlled media ID without transferring originals between them.

### Management and progress (schema 5)

Job progress is a derived, generation-fenced side table, updated when the
decoder announces planned sample slots and actual model stages/passes complete.
Polling is read-only and tenant-filtered. A cancellation or deletion fences
the obsolete generation before it can commit results. A single worker owns
cleanup of retired internal source paths; reset and batch-delete retire them
transactionally. HTTP upload admission captures a tenant reset epoch/change
cursor before multipart consumption, preventing already-admitted uploads from
resurrecting records deleted or reset during transfer. Set-based tombstones
preserve sequence continuity without materializing a full tenant library.
Camera snapshots use the same local Engine under its inference lock, a
single global live slot, strict request bounds, and no store writes.

### Visual gallery and explicit uncertainty

The gallery endpoint uses the tenant/category/media_id covering index and
keyset cursor. It obtains at most twelve previews and bounded selected
prediction payloads from a single SQLite read snapshot. Category counts
come from transactional category_members/category_counts. JSON timestamp
matching prevents a later video-frame location from being drawn on the
first retained preview. Other categories are not rendered. Gallery cards
show missing previews rather than synthesizing originals.

The default automatic pipeline adds one general infrastructure grounding
group (bounded by twelve extended passes). Overlapping explicitly competing
whole-object labels are flagged, not automatically merged or re-scored.
Source evidence comes from actual class/geometric fusion. A low raw score
may name an actual object, and a high raw score can be wrong. Independent
labeled calibration is still required for a probability estimate.

Settings and model cards are human-readable. Session preferences only
change new/reindexed jobs; deployment resource limits are read-only to
tenants. An optional separate admin credential enables one explicit pinned
verify/install-missing maintenance operation at a time. Shared model
mutation is never authorized by a tenant token alone.
