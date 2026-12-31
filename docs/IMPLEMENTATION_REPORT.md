# Visual — implementation report (2026-12-31)

Repository: [SchBenedikt/visual](https://github.com/SchBenedikt/visual).
Status: initial working backend, not a feature-complete production release.
No deployment, tag or release was performed.

## 1–3. Architecture, relationship to Face, capabilities

`visual_core/` owns config, taxonomy, model integrity, inference, media decoding,
SQLite persistence and optional FAISS. `visual_service/` owns the reusable
service, HTTP API, worker/queue and CLI/client. `scripts/` houses reproducible
benchmarks; `tests/` includes real inference, API, security and deterministic
tests; `docs/` contains design decisions and measured results. See
[architecture](ARCHITECTURE.md). Face main was inspected at its pinned
a2556742 revision, including its Python packages, service contract, model
integrity, storage, documentation, tests, Docker and benchmark conventions.
Visual reuses that split and independent-service approach, choosing SQLite
and optional FAISS rather than embedding Face's identity/grouping logic.

Working: object boxes, scene alternatives, attributes, activities/event hints
(opt-in/uncertain), real multilingual embeddings and text/image/similar search,
OCR (optional local Tesseract), sampled video, correction/exclusion, tenant
authentication, bounded persistent jobs, idempotency, corrections, versioned
storage, batch uploads/metadata and incremental sync. Inference is offline once
weights are explicitly downloaded. Image/multimedia support follows actual
Pillow/FFmpeg supported decoders. No artificial model predictions on failure.

## 4–5. Models and licenses

RT-DETR R50 80-class COCO model and SigLIP 2 base patch16 at specifically pinned
upstream revisions, both Apache-2.0. Tesseract Apache-2.0; FAISS MIT. Application
MIT. Model weights are not redistributed. See [model registry](MODELS.md) and
[security](../SECURITY.md). RT-DETR is a real localized detector; SigLIP gives
shared multilingual image/text representations and open-vocabulary candidates
without implying boxes. Other model families are research options, not
implemented or benchmarked competitors.

## 6–9. Actual quality and scalability

See the [full evaluation report](EVALUATION.md), raw JSON and reproduction
scripts. On the diagnostic 48-image COCO subset, high confidence threshold .75
achieved 91.38% precision and 40.36% recall; balanced .55 delivered 84.23%
precision and 55.58% recall. One-label scene holdout (37 images): 25/25 accepted
top-1 scene predictions matched, coverage and recall 67.57%, top-1 over all
images 86.49%. These counts were reproduced after updating to PyTorch 2.16 and Transformers 5.27. This is not a robust general 90% accuracy guarantee.

The synthetic corpus includes 10k through 1M normalized 768-dimensional
embeddings and a separate 5M metadata-only extension. At 1M, category p95
improved from 404.54 ms to 1.31 ms; single media lookup p95 3.24 ms and batch
1000 metadata lookup p95 57.32 ms. Approximate IVF-SQ8 demonstrated 150 ms
warm p95 with low recall; at all probes the later 3-query trial observed
100% Recall@20 with 484 ms p95. High-recall p95 <250 ms remains open.
These are storage measurements, not real image-indexing throughput.

## 10–11. Hardware and resource requirements

CPU used in the test environment: AMD EPYC 9V74 virtual CPU, nine logical
processors, ~9.7 GiB RAM. Model weights ~1.7 GB, peak RSS ~2.59 GiB during
final-runtime real evaluation; 1M synthetic SQLite database ~5.0 GB, optional
FAISS ~815 MB; 5M metadata extension database ~6.3 GB. Production size depends
on OCR, detections, media, WAL, queue, and index settings. CPU deployment
works; CUDA/MPS device selection exists but physical GPU, Mac M4 Pro, Xeon
E-2276G, ARM64 and TrueNAS performance are not verified. Install and
hardware guidance in [INSTALLATION](INSTALLATION.md).

## 12–13. API, safety and privacy

OpenAPI /docs and /openapi.json, /api/v1/analyze and batch, media details/batch/
delete/correction/exclusion, text/similar/image search, jobs/cancel, category
directory and pages, sync, stats and metrics. See [API](API.md).
Separate high-entropy tenant tokens, composite tenant keys, per-tenant
sync cursors, scope-restricted index and exact reranking, fenced generations,
input limits, no remote fetch, local safetensors checksums, redacted errors
and no model inference uploads. Security limitations are explicitly tracked:
one unresolved Pillow ImageMath-specific advisory without a fix, no usage of
that API, no formal hostile-input or penetration audit. Connectors must
revalidate file ACLs independently, never use a global token.

## 14. Tests

Actual fresh Python 3.12 environment. The initial real API test caught and
fixed a NumPy boolean serialization defect. Updated security dependencies
were checked with pip check, actual model inference, multipart API and
tenant-isolated search. Latest non-inference suite includes 18 checks;
two separate tests exercise real model inference including HTTP ingestion.
Formatting/lint passes. GitHub CI and Docker build configuration are present;
CI is independently recorded on GitHub Actions, not claimed locally green.
The cloud machine did not have a Docker daemon to verify image build.
The final dependency audit details and limitations are in [SECURITY](../SECURITY.md).

## 15–16. Known limitations and highest-priority next work

1. **Quality:** full COCO/Places/LVIS and unambiguous per-class multi-label
   datasets, proper mAP and calibrations, genuine multilingual queries.
2. **Throughput:** batch actual model calls, evaluate optimized ONNX/OpenVINO
   and GPU/MPS. A million real photos have not been inferred in the benchmark.
3. **ANN:** build a continuously maintained, transactionally versioned
   high-recall index for live indexing; run concurrent and cold-cache tests.
4. **Media:** add tested captioning, fine-grained models, scene-change/keyframe
   detection, temporal tracking and real video quality benchmarks; OCR language
   detection/handwriting remains open.
5. **Operations:** confirm Docker and Linux ARM64, native Apple/CUDA, full
   dependency and static type/security gate, backup/restore with pending jobs,
   robust long-term job/index retention and production connector acceptance.

These features are not hidden behind fake implementations. Caption endpoint
explicitly returns 501. No user photos, production Nextcloud or existing Face
repository were changed.

## 17. Install

Read [README](../README.md) for native virtualenv, model download and Docker
Compose, [INSTALLATION](INSTALLATION.md) for resource controls and backups,
and [INTEGRATION](INTEGRATION.md) for Face/Nextcloud. Begin with a test tenant
and synthetic/non-sensitive media, then evaluate on target hardware.
