# Visual

**Private visual intelligence · local object detection · semantic media search**

Visual turns photographs and sampled videos into searchable visual metadata.
It is the independent sister project to [Face](https://github.com/SchBenedikt/face):
Face indexes people; Visual indexes objects, scenes, visual attributes and text.
Combine both using your application’s stable media IDs. Neither Nextcloud nor
Face is required to deploy Visual.

Visual is a self-hosted development release, not a production certification.
Accuracy and throughput are presented as measured, not guaranteed.

![Actual Visual Streamlit profile comparison of an AI-generated park scene: Fast and Maximum detections with object crops and real pass counts](docs/assets/screenshots/profile-comparison.jpg)

These are genuine browser captures of the implemented app connected to its local
CPU backend. The AI-generated demo is **not annotated ground truth**. On this
image Fast produced 5 localized detections (3 small) with one pass; Maximum
produced 14 localized detections (5 small) across 16 passes. Extra detections can
be false positives, especially at the lower Maximum threshold. No recognition
outcomes were edited for the screenshot.

<details>
<summary>Screenshot gallery</summary>

![Actual media library with the two indexed profile results](docs/assets/screenshots/media-library.jpg)

![Recognition inspector with bounding boxes, dog crop, source and raw scores](docs/assets/screenshots/recognition-inspector.jpg)

![Real tenant dashboard showing processed jobs and category counts](docs/assets/screenshots/dashboard.jpg)

![Actual exact semantic text retrieval of the two indexed park variants](docs/assets/screenshots/semantic-search.jpg)

![Actual queue with both completed inference jobs](docs/assets/screenshots/processing-queue.jpg)

</details>


## Highlights

| Recognition | Operations | Privacy |
|---|---|---|
| RT-DETR global + adaptive multiscale overlapping tiles; class-aware merge | Durable tenant-scoped jobs, cancellation, retries, deduplication | No image upload to external AI services |
| Optional pinned R18, RT-DETRv2, Grounding DINO | REST API, bounded media pages, exact search and opt-in ANN | Verified local safetensors, no remote model code |
| SigLIP 2 visual/text embeddings, local optional OCR, sampled video | Standalone Streamlit web interface, review/history and JSON result export | Opt-in bounded JPEG preview, no retained original |

## Recognition profiles

| Profile | Default object score | Extra work |
|---|---:|---|
| Fast | .75 | One global pass; optional explicitly downloaded R18 selector |
| Balanced | .55 | Up to 4 tiles if high resolution and missing/small/uncertain global evidence |
| Accurate | .45 | Up to 9 tiles on eligible images, semantic mirror consistency |
| Maximum | .35 | Up to 16 tiles on eligible images, semantic mirror consistency |

Override tiling, threshold, tile size (128–2048), overlap (0–.5), and budget
(1–16) per job. Tiles cover the full image without silently dropping regions.
Raw detector scores are not calibrated probabilities; uncertain or crop-edge
detections are marked. Optional custom English vocabulary is always flagged
uncertain. Completely invisible objects cannot be verified.

## Accuracy and performance

The new paired 12-image COCO diagnostic uses an independent seed (2027), fixed
IoU≥.5 and same-category one-to-one matching. The 48-image prior test and
results under different hardware must not be compared as if identical.
At threshold .75, global R50 precision is 97.4%, recall 39.4%; bounded tiled
R50 precision 95.3%, recall 43.6%. At .90 both observed precision values are
100% on this *small* diagnostic, with recall only 17.0% and 24.5%. These are
not universal guarantees. 99.9% is an aspirational engineering objective,
not a demonstrated operating point.
See [revision evaluation](docs/REVISION_REPORT.md) for paired results, actual
coverage, runtime cost, limitations, and reproducible commands.

## Quick start (native CPU)

Python 3.11–3.13 (3.12 validated). Install FFmpeg, Tesseract and desired OCR
language data through your OS package manager.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[inference,ann,web]'
visual download-models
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
docker compose -f docker-compose.web.yml build
docker compose -f docker-compose.web.yml run --rm visual download-models
docker compose -f docker-compose.web.yml up -d
```

The web service publishes only to loopback; the backend stays internal. Use a
restricted HTTPS reverse proxy for remote access. The backend-only
`docker-compose.yml` remains supported. CPU is first-class. Native macOS
is required for MPS; Docker Desktop Linux containers cannot directly use Apple
Metal. Release-triggered GHCR builds configure tags, image scanning, SBOM and
provenance; no image publication is claimed until CI confirms it. See
[installation and hardware](docs/INSTALLATION.md).

## API and large libraries

```bash
curl -H "Authorization: Bearer $TOKEN" \
  -F 'media_id=nextcloud-file-123' -F 'file=@photo.jpg' \
  -F 'configuration={"profile":"accurate","retain_preview":true}' \
  http://127.0.0.1:8080/api/v1/analyze
curl -H "Authorization: Bearer $TOKEN" \
  http://127.0.0.1:8080/api/v1/media/nextcloud-file-123
curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"text":"Ein Hund im Schnee","limit":10}' \
  http://127.0.0.1:8080/api/v1/search
```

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
- [Revision audit](docs/REVISION_AUDIT.md) and [implementation report](docs/REVISION_REPORT.md)
- [Architecture and Face comparison](docs/ARCHITECTURE.md)
- [API](docs/API.md), [Face/Nextcloud integration](docs/INTEGRATION.md)
- [Model provenance, licenses and evaluation](docs/MODELS.md)
- [Configuration and hardware](docs/INSTALLATION.md)
- [Security and privacy](SECURITY.md), [prior evaluation](docs/EVALUATION.md)
- [Contributing](CONTRIBUTING.md)

Software: MIT. Model weights and evaluation datasets retain separate licenses;
weights and datasets are not included. The project demo photograph is
AI-generated, not annotated evaluation ground truth.
