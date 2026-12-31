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
