# Visual

Local visual recognition and semantic media search. Visual is the independent
sister project to [Face](https://github.com/SchBenedikt/face): Face recognizes
people; Visual indexes objects, scenes, visual attributes, and searchable image
embeddings. Applications can combine results using their own stable media IDs.
No Nextcloud or Face server is required.

**Development status:** initial implementation; not yet a production-certified release.
Accuracy, throughput and hardware compatibility are documented as measured, not
advertised. In particular, 90% precision is an evaluation target, not a guarantee.

## What works

- Real local RT-DETR object detection (COCO categories, normalized bounding boxes)
  and SigLIP 2 multilingual visual/text embeddings, scene and context labels.
- Four configurable profiles; no face identification or sensitive-person inference.
- OCR through local Tesseract (opt-in), sampled video through FFmpeg.
- Persistent, tenant-isolated SQLite job queue, per-content result reuse within
  a tenant, retries, cancellation and generation fencing.
- Versioned HTTP API and embeddable Python service; batch media operations,
  cursor-based synchronization, correction and exclusion, exact search and
  optional FAISS IVF-SQ8 approximate search with authoritative exact reranking.
- Local verified safetensors model files; no remote-code execution or media
  transmission during inference.

## Quick start (Linux/macOS)

Python 3.11–3.13 (tested on 3.12). Install FFmpeg, Tesseract and the desired OCR
language data through your operating system package manager. On Debian/Ubuntu:
```bash
sudo apt install python3-venv ffmpeg tesseract-ocr tesseract-ocr-eng tesseract-ocr-deu
python3 -m venv .venv
source .venv/bin/activate
# CPU-only PyTorch on Linux: avoid downloading GPU wheels.
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[inference,ann]'
visual download-models
visual verify-models
visual doctor
```

On Apple Silicon install PyTorch using PyPI rather than the Linux CPU index;
try `VISUAL_DEVICE=mps` or use `cpu`. No physical Mac/GPU test is implied.

Generate and store a high-entropy secret in a local password manager:
```bash
TOKEN=$(visual token)
export VISUAL_TOKENS_JSON="$(python -c 'import json,sys; print(json.dumps({"local":sys.argv[1]}))' "$TOKEN")"
visual serve --host 127.0.0.1 --port 8080
```
In another shell, set TOKEN to that secret without pasting it into logs or code.
```bash
curl -H "Authorization: Bearer $TOKEN" \
  -F 'media_id=nextcloud-file-123' -F 'file=@photo.jpg' \
  http://127.0.0.1:8080/api/v1/analyze
curl -H "Authorization: Bearer $TOKEN" \
  http://127.0.0.1:8080/api/v1/media/nextcloud-file-123
curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"text":"Ein Hund im Schnee","limit":10}' \
  http://127.0.0.1:8080/api/v1/search
```

The analysis response contains a durable job ID; poll the job or sync changes.
The first request loads models; the core recognition weights require about
1.7 GB on disk. Individual source uploads are temporarily staged and removed
when the job reaches a terminal state. Results remain until deleted.

## Docker / TrueNAS SCALE

Copy `.env.example` to `.env`, replace its sample password with a generated
secret, and run:
```bash
docker compose build
docker compose run --rm visual download-models
docker compose up -d
docker compose logs -f visual
```

The compose service publishes only to localhost. For a remote client put it
behind authenticated HTTPS and restrict network access. Persistent data and
model volumes are separate. No GPU is required. Native macOS is recommended for
MPS because Docker Desktop Linux containers cannot directly use Apple Metal.
See [installation and hardware](docs/INSTALLATION.md). The Docker files and CI
are included; a local Docker daemon was not available during this implementation.

## Documentation

- [Implementation report](docs/IMPLEMENTATION_REPORT.md)
- [Architecture and Face comparison](docs/ARCHITECTURE.md)
- [API and integration](docs/API.md), [Face/Nextcloud integration](docs/INTEGRATION.md)
- [Model provenance, licenses and evaluation](docs/MODELS.md)
- [Configuration and deployment](docs/INSTALLATION.md)
- [Security and privacy](SECURITY.md)
- [Performance and validation](docs/EVALUATION.md)
- [Contributing](CONTRIBUTING.md)

Software: MIT. Model weights and evaluation datasets have separate licenses;
weights and datasets are not included in this repository.
