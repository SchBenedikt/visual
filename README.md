# Visual

**Private visual intelligence · local object detection · semantic media search**

Visual turns photographs and sampled videos into searchable visual metadata.

## Companion project: Face

[**Face Search**](https://github.com/SchBenedikt/face) is the independent,
local-first face search project for finding people in your own photo collection.
Use Visual for objects, scenes, materials, attributes, and text, and Face for
face search. Both projects run on their own; applications using both can
associate results through stable media IDs. Neither requires Nextcloud.

Visual is a self-hosted development release, not a production certification.
Accuracy and throughput are presented as measured, not guaranteed.

![Actual Visual Streamlit automatic recognition of an AI-generated park scene](docs/assets/screenshots/accuracy-first-analysis.jpg)

These are genuine browser captures of the English-only Streamlit application
connected to a local CPU backend. The AI-generated demo has a small,
manually selected target annotation for a qualitative localization diagnostic;
it is not independent or exhaustive ground truth. Additional candidates
can be false positives. No recognition results were drawn or invented.

<details>
<summary>Screenshot gallery</summary>

![Actual media library with the indexed demo](docs/assets/screenshots/media-library.jpg)

![Recognition inspector with bounding boxes, dog crop, source and raw scores](docs/assets/screenshots/recognition-inspector.jpg)

![Real tenant dashboard showing processed jobs and category counts](docs/assets/screenshots/dashboard.jpg)

![Actual exact semantic text retrieval of the indexed demo](docs/assets/screenshots/semantic-search.jpg)

![Actual queue with the completed inference job](docs/assets/screenshots/processing-queue.jpg)

![Actual measured benchmark dashboard](docs/assets/screenshots/product-benchmark.jpg)

</details>


## Highlights

| Recognition | Operations | Privacy |
|---|---|---|
| RT-DETR global + adaptive multiscale overlapping tiles; class-aware merge | Durable tenant-scoped jobs, cancellation, retries, deduplication | No image upload to external AI services |
| Pinned Grounding DINO + native OWLv2 source specialization + image-conditioned concept retrieval | REST API, bounded media pages, exact search and opt-in ANN | Verified local safetensors, no remote model code |
| SigLIP 2 visual/text embeddings, material hypotheses, optional OCR, sampled video | Standalone Streamlit web interface, batch uploads, review/history, private JSON/CSV and annotated JPEG export | Opt-in bounded JPEG preview, no retained original |

## One automatic, accuracy-first pipeline

Visual automatically combines global RT-DETR, adaptive full-coverage tiles,
SigLIP 2 image-conditioned concept retrieval and Grounding DINO localization.
The default vocabulary extends beyond COCO into architecture, art, foliage,
wearables, tools and ordinary objects. With the verified OWLv2 checkpoint
installed, the automatic source-specialized pipeline preserves the exact
closed COCO RT-DETR/DINO detections and uses an independent native OWLv2
joint-vocabulary branch for broader objects. Primary RT-DETR, concept retrieval,
Florence generation and semantic features are shared rather than recomputed
for each branch; only the additional grounded branch and its bounded crop
evidence add work. No unvalidated novel closed-category proposals are promoted.
Alternate-source proposals remain inspectable as explicit raw diagnostics,
separate from normal indexed detections and gallery results. The image-conditioned pass ranks a
larger local concept bank and grounds the leading phrases; its ranking scores
are proposals only, not detected objects. The pinned native Florence-2 model
also proposes additional concepts and approximate locations. A new Florence
concept becomes an object only when independently localized by RT-DETR,
Grounding DINO or OWLv2. Existing real detector boxes can be corroborated by matching
Florence proposals. Actual crop-level SigLIP 2 contrast against alternative
concepts adds independent semantic evidence. Raw detector scores are unchanged;
strongly disagreeing or unassessed candidates stay inspectable without being
promoted to the normal supported-object overlay. Materials remain distinct,
unlocalized image-level hypotheses.

No speed/quality profiles are selectable. Legacy API profile values are
accepted but map to the same automatic pipeline. Bounds remain explicit:
up to nine regular adaptive tiles by default, up to twelve DINO grounding
passes per frame, up to four additional OWLv2 joint-vocabulary passes and at
most one Florence-proposal grounding pass per source branch, and sampled video. At most 32 non-person object regions per
source branch per frame receive batched crop evidence and embeddings; retained
region vectors are remapped to actual final prediction sequences (up to 64 per
frame in the dual-source pipeline). Supported-only presentation
is automatic, not a required human verification workflow. Users can inspect
all provisional raw candidates or supply optional category corrections. The web app suppresses
person boxes by default; generic person rectangles may guide accessory crops
without identifying people. Use [Face](https://github.com/SchBenedikt/face)
separately for face and identity analysis. No private media leave the backend.

Missing OWLv2, Grounding DINO and Florence weights are reported; compatible
existing model directories retain their prior baseline behavior when OWLv2 is
absent. `visual ensure-models` installs the default six pinned checkpoints
safely, including OWLv2 and SAM 2.1. Existing corrupted weights fail
verification rather than being silently reused. Use `extended_vocabulary=required`
when a degraded base-only result is unacceptable.

## Accuracy and performance

See the [learned multiview proposal admission and native RF-DETR research](docs/MULTIVIEW_ADMISSION.md) for paired actual inference, independent frozen validation/test gates, proposal geometry ceilings, and reproducible local training. Experimental scores and oracle bounds are not deployed accuracy.

See [actual primary-admission integration](docs/INTEGRATED_MULTIVIEW.md) for the corresponding real production media-entrypoint evaluation, including native SigLIP downstream processing and the default overlay policy. The complete optional hybrid remains unvalidated.

See [independent RF corroboration](docs/RF_CORROBORATION.md) for a separate experiment that provides additional evidence only for existing hidden primary boxes, rather than adding RF-only proposals.

See [bulk native multi-source research](docs/BULK_NATIVE_RESEARCH.md) for the 544-image frozen experiment, actual trained proposal rank, held-out gains and failed deployment gate. Its compressed raw replay is checked in and independently verified in CI; the complete optional hybrid was interrupted by a hardware storage guard. No production recognition defaults were changed.

See [source-specialized quality evaluation](docs/SOURCE_SPECIALIZATION.md) for paired actual inference, closed-object invariant, broader event targets, blinded raw error review, and resource limitations.

The historical paired 12-image COCO diagnostic uses an independent seed (2027), fixed
IoU≥.5 and same-category one-to-one matching. The 48-image prior test and
results under different hardware must not be compared as if identical.
At threshold .75, global R50 precision is 97.4%, recall 39.4%; bounded tiled
R50 precision 95.3%, recall 43.6%. At .90 both observed precision values are
100% on this *small* diagnostic, with recall only 17.0% and 24.5%. These are
not universal guarantees. Precision, recall and F1 ≥ 96% are current development goals,
not a demonstrated operating point. The paired independent 20-image COCO evaluation
measured 70.1% precision, 69.1% recall and 59.0% mAP@50:95 for mapped closed
classes; broader categories and partially occluded instances are not represented
by those figures. The web benchmark dashboard exposes the measured split,
raw counts, small-object metrics, limitations and archive hashes.
See the [current broad-vocabulary evaluation](docs/EXTENDED_RECOGNITION_REPORT.md) for actual same-input comparison, qualitative failures and measured limits. The [historical revision evaluation](docs/REVISION_REPORT.md) retains paired closed-set results, actual
coverage, runtime cost, limitations, and reproducible commands.

## Quick start (native CPU)

Face-style helpers: `./scripts/setup.sh`, `./scripts/start.sh service`,
`./scripts/start.sh web`, `./scripts/start.sh doctor`, and `make check`.
Manual installation below remains supported.

Python 3.11–3.13 (3.12 validated). Install FFmpeg, Tesseract and desired OCR
language data through your OS package manager.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[inference,ann,web]'
visual ensure-models
visual verify-models
visual doctor
```

On macOS install PyTorch from PyPI rather than the Linux wheel index. Native
MPS/CUDA are optional and have not been independently measured here.

Generate a tenant credential; do not copy it into logs or code:

```bash
TOKEN=$(visual token)
export VISUAL_TOKENS_JSON="$(python -c 'import json,sys; print(json.dumps({"local":sys.argv[1]}))' "$TOKEN")"
visual serve --host 127.0.0.1 --port 8080
```

In another terminal:

```bash
export VISUAL_WEB_API_URL=http://127.0.0.1:8080
streamlit run visual_web/app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

Open localhost:8501 and use your tenant token. See [web documentation](docs/WEB.md).

## Docker / TrueNAS SCALE

Copy .env.example to .env, generate a unique secret and configure volumes.

```bash
docker compose -f docker-compose.web.yml up --build -d
```

A one-shot model-setup container downloads missing default weights, verifies installed files, then permits the API and frontend to start. The model volume is persistent. No weights are downloaded during inference.

The web service publishes only to loopback; the backend stays internal. Use a
restricted HTTPS reverse proxy for remote access. The backend-only
`docker-compose.yml` remains supported. CPU is first-class. Native macOS
is required for MPS; Docker Desktop Linux containers cannot directly use Apple
Metal. An optional experimental CUDA 13.2 image and Compose override are available
for compatible NVIDIA hosts; GPU inference/build is not yet validated.
Release-triggered GHCR builds configure tags, image scanning, SBOM and
provenance; no image publication is claimed until CI confirms it. See
[installation and hardware](docs/INSTALLATION.md).

## API and large libraries

```bash
curl -H "Authorization: Bearer $TOKEN" \
  -F 'media_id=nextcloud-file-123' -F 'file=@photo.jpg' \
  -F 'configuration={"retain_preview":true,"extended_vocabulary":"required"}' \
  http://127.0.0.1:8080/api/v1/analyze
curl -H "Authorization: Bearer $TOKEN" \
  http://127.0.0.1:8080/api/v1/media/nextcloud-file-123
curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"text":"Ein Hund im Schnee","limit":10}' \
  http://127.0.0.1:8080/api/v1/search
```

The image-analysis frontend accepts multiple files through bounded batch
submission and displays per-item admission outcomes. Download JSON/CSV
metadata and annotated retained-frame JPEGs directly from the authenticated
media detail, with selectable original/annotated preview and zoom. The
versioned API also supports `GET /api/v1/media/{id}/export?format=csv`.
See [batch and export API](docs/API.md#batch-analysis-and-portable-exports).

Analysis returns a durable job ID; poll or sync changes. Individual source
uploads are staged temporarily and removed after terminal job state. Metadata,
corrections and optional private previews remain until deleted. Exact search
remains default; approximate IVF-SQ8 has measured recall/latency limitations
and is explicit opt-in. Chunked retrieval and the paginated web client avoid
materializing a whole library. Synthetic scaling is not real image ingestion.

## Architecture and docs

```text
Browser / Streamlit ── authenticated API ── durable queue ── local inference
CLI / integration  ─────────────────────── tenant SQLite ─── vector search
                                            │
                                   pinned model manifests
```

- [Web application and deployment](docs/WEB.md)
- [Fundamental high-accuracy recognition review](docs/HIGH_ACCURACY_REVIEW.md)
- [Supervised region classifier pilot](docs/REGION_CLASSIFIER_PILOT.md)
- [Supervised real-proposal verifier pilot](docs/PROPOSAL_VERIFIER.md) ([actual benchmark screenshot](docs/assets/screenshots/proposal-verifier.jpg))
- [Adaptive detail proposal research](docs/ADAPTIVE_PROPOSALS.md) (independent COCO gate rejected the candidate; production unchanged)
- [Complementary GroundingDINO proposal research](docs/COMPLEMENTARY_DINO.md) (both independent quality gates failed precision; production unchanged)
- [Reproducible quality protocol](docs/QUALITY_PROTOCOL.md)
- [High-resolution OCR and measured results](docs/OCR.md)
- [Product integration validation](docs/PRODUCT_INTEGRATION.md)
- [Revision audit](docs/REVISION_AUDIT.md) and [implementation report](docs/REVISION_REPORT.md)
- [Architecture and Face comparison](docs/ARCHITECTURE.md)
- [API](docs/API.md), [Face/Nextcloud integration](docs/INTEGRATION.md)
- [Model provenance, licenses and evaluation](docs/MODELS.md)
- [Configuration and hardware](docs/INSTALLATION.md)
- [Security and privacy](SECURITY.md), [prior evaluation](docs/EVALUATION.md)
- [Contributing](CONTRIBUTING.md)

Software: MIT. Model weights and evaluation datasets retain separate licenses;
weights and datasets are not included. The project demo photograph is
AI-generated, with a non-exhaustive selected-target annotation for diagnostics.

## Index management and live camera

The English web app includes an **Index management** workspace with explicit
deletion, preview/job cleanup, original-only reindex and a tenant reset plan
with affected counts and typed confirmation. Job stages, actual detector
passes and elapsed time update live; analyzed results appear automatically
on the same page. **Live camera recognition** is opt-in manual snapshot
analysis using the same automatic models. Camera frames do not enter the
media index and no realtime frame-rate claim is made.

![Real synthetic camera recognition in Visual](docs/assets/screenshots/camera-recognition.jpg)

See [Index management verification](docs/MANAGEMENT_REPORT.md) for measured
100,000-record reset, actual browser/fake-camera validation and limitations.

## Visual galleries, model controls and real-event evaluation

Choose an object category to browse **every matching media record** through
bounded keyset pages. Each card uses the actual retained thumbnail and only
the selected category's normalized boxes from that preview frame. Missing
previews and nonlocalized tags/materials remain visible as results without
fabricated boxes. Original filenames are optional details, not navigation.

Raw scores are explicitly model-specific values, not probabilities.
Dashed boxes and competing-label notes identify review candidates; observed
support from distinct model families is distinguished from correlated passes.
The default detail, category and camera overlays show independently supported
and strong primary-model-only detections. The latter are dashed and explicitly
not independently corroborated; all lower-evidence raw candidates are accessible
explicitly. Category browsing still includes all indexed matching media. Optional
confirmation/rejection remains a separate human correction.

The model workspace provides installed/loaded status cards and administrator-
only pinned verification/install-missing controls, while Settings provides
actual session recognition defaults and readable deployment limits. The
automatic quality pipeline is unchanged in principle; an additional bounded
public-space vocabulary group broadens common architecture and equipment.

On three actual licensed event/market photographs, the previous pipeline
matched **11/18 selected visible targets**; the development retest matched
**15/18** after adding broader infrastructure vocabulary. A separately
predeclared accessory holdout matched 3/3 selected objects. These small,
non-exhaustive diagnostics are not generalized accuracy, mAP or calibration.
See [real-event and gallery evaluation](docs/REAL_EVENT_GALLERY_REPORT.md)
for exact data provenance, measured outcomes, residual false positives and
reproducible commands.

![Actual visual-first selected object gallery](docs/assets/screenshots/selected-object-gallery.jpg)

![Actual recognition settings cards](docs/assets/screenshots/settings-cards.jpg)

![Actual model status cards](docs/assets/screenshots/model-cards.jpg)

The gallery screenshot uses duplicate synthetic demo records intentionally to test pagination; all highlighted boxes are actual model results. Real-event diagnostic originals are linked, not redistributed.


## Object intelligence

- Select a localized region to compute a genuine SAM 2.1 pixel mask on the
  retained first-frame preview (up to 960 pixels on its longest side). Masks
  use compact bounded run-length encoding, not box-shaped approximations. The
  raw predicted mask quality is not semantic correctness. Original-resolution
  masks are not yet supported because the original is not retained.
- Visual stores up to 32 actual SigLIP 2 non-person crop embeddings per sampled
  frame. Compare individual object regions, rather than entire photos; search
  returns at most 12 tenant-scoped matches and their actual matching boxes.
  This is visual similarity, not identity or a probability.
- Geometric scene graphs report image-plane containment, overlap, left-of and
  above relations only. They do not infer physical interaction, intent or
  identity. Florence concept proposals are separately labeled as hypotheses.
- Schema 6 adds generation-scoped region artifacts, cascades with prediction
  replacement/delete/reset, and copies compatible region vectors only within
  the same tenant. Clearing previews also clears their masks. Existing media
  remain readable, but new region embeddings require original reindexing.
- macOS ANN now isolates native FAISS in a bounded subprocess; failed/stale
  snapshots fall back to exact tenant-scoped retrieval. See [runtime report](docs/ANN_RUNTIME.md).

See [object intelligence and precision report](docs/OBJECT_INTELLIGENCE.md)
and [official dataset evaluation](docs/OFFICIAL_BENCHMARKS.md) for measured
results, model provenance and limitations. No general accuracy guarantee or
realtime camera claim is made.
