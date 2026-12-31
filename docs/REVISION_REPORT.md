# Second revision: measured implementation report

Baseline commit: fa1006dc81af39ea8131ee41d5f244d786d2b737.

## Implemented

- Bounded full-coverage overlapping tiles with adjustable crop resolution, overlap,
  budget, score, and profile-dependent adaptive escalation; normalized original
  coordinates, class-wise suppression, provenance and crop-edge uncertainty.
- Pinned optional R18/R50v2 and Grounding DINO Tiny model selection. Weights remain
  offline-first safetensors, verified by manifest; no remote code. Explicit
  custom-vocabulary output always uncertain. No claim for completely hidden objects.
- Per-frame detection, semantic and OCR diagnostics; pipeline fingerprint bumped.
- Tenant-safe general keyset-paginated media list and opt-in metadata-free bounded
  JPEG preview (max 256 KiB), correction history, keyword-only retrieval, dashboard
  and configuration APIs. No original photo retained beyond inference spool.
- Standalone authenticated Streamlit with live dashboard, media browser, actual
  analysis, profile comparison, preview crop/tiles, semantic and OCR retrieval,
  category pages, category-level review, model status, evaluation, queue and
  settings/health. See [WEB.md](WEB.md) for precise limitations.
- Separate frontend Docker image and Compose, release-triggered GHCR builds with
  native image health smoke checks, vulnerability scan, multi-arch, SBOM/provenance.
  No release or actual new image publication was triggered.
- Setuptools upgrade before CI audit rather than ignoring the 3.11 runner vulnerability.

## Real paired evaluation

[Machine-readable JSON](multiscale-diagnostic.json), 12 seeded COCO validation
images (seed 2027, 94 object annotations), pinned dataset shard
cf0b22332314a937e9dc8a1957b21725430bb41d. Greedy one-to-one same-category IoU≥.5,
no iscrowd field in data, not official COCO AP. Fixed post-fusion threshold sweep
of candidates inferred at score .05. Four overlapping 320 px crops where
possible, exact paired samples; no thresholds fitted. Timings are detector-only,
warm single-process runs on this cloud CPU, 4 threads. Not an Intel E-2276G
measurement. The first run's counts were repeated exactly after a cloud restart;
the JSON is from the repeat.

### Score .75

| Metric | R50 global | R50 tiled | R18 global | R18 tiled |
|---|---:|---:|---:|---:|
| Precision | 97.37% | 95.35% | 100.00% | 92.11% |
| Recall | 39.36% | 43.62% | 35.11% | 37.23% |
| F1 | 56.06% | 59.85% | 51.97% | 53.03% |
| <1% image-area objects recalled | 19/67 | 23/67 | 16/67 | 17/67 |
| <0.1% image-area objects recalled | 0/25 | 1/25 | 0/25 | 0/25 |
| <0.01% image-area group | no annotations | no annotations | no annotations | no annotations |
| Median detector ms | 1,068 | 5,159 | 488 | 2,346 |
| p95 detector ms | 1,151 | 5,259 | 704 | 2,659 |
| Detector images/min | 56.4 | 11.6 | 115.1 | 25.5 |
| Masked-box diagnostic, 4 samples | 3/4 | 3/4 | 3/4 | 3/4 |

R50 tiling detects 4 additional small objects (19 → 23 correct detections; +21%
relative count) at the price of an extra false positive and substantially longer
runtime. At .90 both R50 modes have observed sample precision 100%, but only
16/94 and 23/94 recall. This is **not** 99.9% real-world precision or recall.
R18 is roughly 2.19× faster in median detector latency and 2.04× detector
throughput, but recall falls; keep R50 default and allow R18 opt-in.
The artificial occlusion diagnostic masks 25% of one annotation's bounding box
in each of four images, not ground-truth visible-area fractions. No improvement
was demonstrated there at .75. Real occlusion robustness remains unproven.

## Other measurements and limitations

| Acceptance target | Status |
|---|---|
| Official AP50/AP75/mAP50:95/AP_small | Not measured |
| Independent calibration, large confidence intervals, LVIS/Open Images | Not measured |
| Real-image 200k–1M ingestion | Not measured |
| End-to-end CPU 2× speed | Not measured; detector-only R18 is measured above |
| ONNX/OpenVINO/INT8, native GPU/MPS | Not measured, PyTorch is sole implemented backend |
| 1M vector recall@20 ≥99% and p95 <250ms | Not measured in this revision; initial synthetic sweep in docs/ann-sweep.json did not meet both simultaneously |
| Regional embedding index, hybrid ranking, caption/segmentation | Not implemented |
| Web interaction latency at 1M real files | Not measured; server-side page 12 and preview bound |
| Full-resolution crop, video tracking, SSO, automatic admin model downloads | Not implemented |
| Local Docker build | Attempted; Docker executable absent (exit 127). Previous baseline CI Docker build/start passed; new image build pending GitHub CI |
| GHCR publication | Not published; release-only workflow added |

Reproduce the paired diagnostic:

```bash
pip install pyarrow
python scripts/fetch_evaluation.py --target .local/eval
visual download-models
visual download-models --model detector_fast
OPENBLAS_NUM_THREADS=1 python -m scripts.evaluate_multiscale \
  --parquet .local/eval/coco-val.parquet --models models \
  --output docs/multiscale-diagnostic.json --sample 12 --seed 2027 \
  --threads 4 --tiles 4 --tile-size 320 --occlusion-count 4 \
  --detectors detector detector_fast
```

All existing initial evaluation files remain intact for comparison. No personal
or downloaded benchmark images are included in source control.


## Final verification and real screenshots

- 42 lightweight unit/integration/frontend tests passed (including new or
  extended tests for full-coverage tiles, limits, remapping, duplicate merging,
  tenant preview isolation, listing, correction history, finite coordinates and
  Streamlit login gate); 2 real inference/API tests passed on CPU in 35.14s.
- Additional actual smoke test on the demo resized to 640 pixels: RT-DETRv2
  emitted 13 boxes, R18 9 at .35; Grounding DINO Tiny at .25 returned 7 uncertain
  boxes for supplied English vocabulary (bicycle, bird, dog, bench). This verifies
  model loading/integration, not quality or comparative performance.
- Ruff lint passed. Dependency audit found no new known vulnerabilities; the
  existing unfixed Pillow advisory remains explicitly documented in SECURITY.md.
  The CPU-local torch version was audited separately as torch==2.16.0 without
  known vulnerabilities. No broad advisory suppression. No actual container scan
  or new image publication was conducted in this environment.
- Actual headless Chromium captures of Streamlit using a separate isolated demo
  tenant, actual model inference, real metadata. The 1536×1024 park image is
  AI-generated and not benchmark ground truth. Fast returned 5 localized boxes
  and 3 smaller than 1% of image area; Maximum returned 14 and 5, respectively
  (1 versus 16 detector passes); the latter includes visible false positives in
  the category list. More detections do not imply better accuracy.
  The profile comparison, media browser, recognition inspector and dashboard
  exact semantic search and durable queue screenshots include no private information or credentials. Demo jobs were
  processed in 15.43 and 21.63 seconds, including first-use model load for Fast;
  do not interpret these two heterogeneous timings as a performance benchmark.
