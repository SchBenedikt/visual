# Evaluation and performance — initial development snapshot

**Do not interpret these numbers as production guarantees.** Tests were run on
a Linux AMD EPYC 9V74 virtual CPU environment exposing nine logical processors,
approximately 9.7 GiB RAM, CPU-only PyTorch, four inference threads and the
pinned RT-DETR / SigLIP weights. Not the target Xeon E-2276G, M4 Pro, NVIDIA
GPU or TrueNAS host. Synthetic database benchmarks are not media processing
benchmarks.

## Recognition: 48 real COCO validation images

Seed 2026 selected 48 records from the first shard of
[detection-datasets/coco](https://huggingface.co/datasets/detection-datasets/coco/tree/cf0b22332314a937e9dc8a1957b21725430bb41d)
validation split. Same-category one-to-one greedy IoU >= 0.5 matching against
394 labeled boxes. Dataset conversion omits iscrowd, so crowd adjustment is
unavailable; this is **not official COCO mAP**, nor independent evidence of
general real-library accuracy. Model is trained on COCO train; held-out shard
was not used for fitting.

| Detector threshold | TP / FP / FN | Precision | Recall | F1 | Images with prediction |
|---:|---|---:|---:|---:|---:|
| .35 | 275 / 151 / 119 | 64.55% | 69.80% | 67.07% | 100% |
| .55 (balanced) | 219 / 41 / 175 | 84.23% | 55.58% | 66.97% | 100% |
| .75 (fast, high confidence) | 159 / 15 / 235 | **91.38%** | **40.36%** | 55.99% | 97.92% |
| .80 | 145 / 13 / 249 | 91.77% | 36.80% | 52.54% | 97.92% |
| .90 | 79 / 4 / 315 | 95.18% | 20.05% | 33.12% | 89.58% |

High-confidence diagnostic precision exceeded 90%, but the recall trade-off
is material. The balanced profile produces more useful candidates, and marks
lower confidence predictions uncertain. Full COCO, LVIS/Open Images,
per-category validation and confidence-calibration ECE are still required.
See [raw results](coco-diagnostic.json) for per-category TP/FP/FN and image IDs.

## Scene recognition and multilingual retrieval

32 Places365 validation images (seed 2026, explicitly mapped scene categories)
were compared against all 36 scene labels. [Baseline raw results](scenes-diagnostic.json):
top-1 75.0%, top-5 90.625%. Absolute sigmoid scores were poorly calibrated:
threshold .55 accepted only 1 of 32 images; .25 accepted only 2. Thus simply
raising thresholds would produce misleading precision with almost no coverage.
This diagnostic led to relative scene ranking, explicit uncertain alternatives,
and a candidate top-1 acceptance rule (logit margin >= 1.5 and raw score >= 1e-5).
Raw score and relative taxonomy softmax are both exposed; neither is calibrated
probability of correctness. A disjoint held-out check (seed 2027, 37 rows disjoint from the exploratory
sample) gave top-1 86.49%, top-5 97.30%. The selected margin rule accepted
25/37; all 25 matched the reference (100% diagnostic precision), recall and
coverage 67.57%, F1 80.65%. This is encouraging but only 25 accepted examples;
it is not a robust general 90% guarantee. See [held-out results](scenes-holdout.json).

Original bare category-query retrieval: English macro Recall@5 94.79%, MRR
92.71%; German macro Recall@5 33.33%, MRR 29.28%, on this tiny labeled sample.
Known bilingual category aliases now normalize to the corresponding English
label; arbitrary German sentences still use the multilingual model as supplied.
On the held-out sample, known aliases yield English/German macro Recall@5
97.92%, Recall@10 100%, MRR 100%; equal results because exact taxonomy
aliases map to the same English labels, not an independent multilingual
language-understanding result. Do not generalize retrieval to arbitrary
captions or millions of real images.
OCR, event/activity captions, fine-grained species and video accuracy need
separate representative evaluation.

## Measured CPU inference

| Measurement | Result |
|---|---:|
| Detector cold load and warmup | 11.34 s |
| Detector warm p50 / p95 | 1.97 / 3.84 s |
| Balanced warm p50 / p95 (11 images) | 2.20 / 4.41 s |
| First balanced image including semantic load | 24.89 s |
| Peak process RSS during real evaluation | 2,413,480 KiB (~2.30 GiB) |

The host was also running synthetic benchmarks during part of this test, so
these are not isolated maximum-throughput measurements. With measured CPU
latency, large initial media inference is still expensive; a million-image
library must not be promised instant indexing. Actual batching, ONNX/OpenVINO
and GPU throughput benchmarks remain necessary.

## SQLite synthetic baseline (768-dimensional float32 vectors)

Each synthetic media has a stable key, hash, 768-d normalized vector and one
indexed category. Random seed 2026. Warm lookup trials 100, bulk 1000 IDs 20
trials, directory 10, exact search 5; p95/p99 are descriptive at such small n.
Measured database insert rate excludes decoding, inference and OCR; no actual
image ran for the database rows.

| Media and vectors | Single lookup p95 | Batch 1000 p95 | Exact cosine p95 | Legacy category directory p95 |
|---:|---:|---:|---:|---:|
| 10,000 | 3.86 ms | 67.54 ms | 174.53 ms | 7.49 ms |
| 50,000 | 1.43 ms | 39.31 ms | 464.65 ms | 35.98 ms |
| 100,000 | 1.71 ms | 80.79 ms | 893.23 ms | 35.49 ms |
| 200,000 | 4.38 ms | 63.28 ms | 1,855.24 ms | 73.83 ms |
| 500,000 | 2.20 ms | 54.77 ms | 4,080.08 ms | 161.38 ms |
| 1,000,000 | 3.24 ms | 57.32 ms | 21,451.69 ms | 404.54 ms |

At 1M the baseline SQLite file was 4,985,753,600 bytes; process peak RSS
62,128 KiB (see [raw baseline](storage-benchmark.json) for exact values). Exact
search was clearly the bottleneck, and category listing violated the 100 ms
target at scale.

### Measured optimization

On the same one-million-row corpus, a transactional category summary/index
migration took 16.18 s. Category directory p95 fell from 404.54 to **1.31 ms**
(approximately 309x); category page p95 3.78 ms. FAISS IVF-SQ8 built a
1M-vector snapshot in 29.65 s; snapshot size 815,058,981 bytes; first query
2.99 s including checksum/load; 50 warm calls at nprobe 48 gave p50 95.93 ms,
p95 **150.33 ms**, p99 524.14 ms. But random-vector recall@20 across five
queries was only 40–60% versus exact search; approximate search is explicit
opt-in, never the default. Candidate recall and latency depend strongly on
vector distribution, probe count and memory. Exact reranking does not recover
missing candidates. [A probe sweep](ann-sweep.json) on three deterministic random queries (15
trials per setting, concurrent work on host) measured mean Recall@20 of 43.3%,
60.0%, 78.3%, 100.0% at nprobe 48/64/96/128; corresponding p95 628/602/418/484
ms. Warm p50 at 128 was 281 ms. The CLI defaults to all 128 probes for
conservative quality; lower probe counts are an explicit engineering trade-off.
The original 150 ms p95 was not reproduced in the later concurrent sweep; the
250 ms target is **not demonstrated at high recall**.

An additional four million metadata-only records were committed, for five
million metadata rows with one million vectors. Single-lookup p95 4.72 ms,
bulk 1,000 p95 81.10 ms, category page p95 3.07 ms and directory p95 3.97 ms;
DB 6,299,152,384 bytes. Additional metadata inserted in 100.15 seconds.
This does **not** validate five million embeddings or full photo inference.
Index rebuilds and exact search remain work to optimize. See
[optimized raw results](optimized-benchmark.json).

## Reproduce

From repository root, install the inference, ANN, and dev extras plus PyArrow
for COCO evaluation. Download and verify the two pinned models. Dataset images
are never committed. Use the evaluation dataset terms appropriate to your use.

```bash
PYTHONPATH=. python scripts/evaluate_coco.py --parquet /path/to/val-00000.parquet \
  --models models --sample 48 --seed 2026 --output docs/coco-diagnostic.json
PYTHONPATH=. python scripts/evaluate_scenes.py --manifest /path/to/places/manifest.json \
  --models models --output docs/scenes-diagnostic.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python scripts/benchmark_storage.py \
  --directory /path/to/new-empty-bench --scales 10000 50000 100000 200000 500000 1000000 \
  --output docs/storage-benchmark.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python scripts/benchmark_optimized.py \
  --db /path/to/new-empty-bench/synthetic.sqlite --ann-dir /path/to/ann \
  --metadata-max 5000000 --output docs/optimized-benchmark.json
```

Use a dedicated scratch disk (10+ GB for the DB/index and scratch, in addition
to model weights), never a production photo database. Cold-cache and concurrent
request experiments, calibrated AP/mAP, native GPU/Mac tests and an exhaustive
security assessment are outstanding.

## Release blockers

This is a functioning initial development backend, not a feature-complete
1.0 release. Not implemented: captioning, fine-grained specialist models,
automatic video scene/keyframe tracking, complete language detection, automatic
batch ML inference, feature-level reindex/migration, distributed serving,
continually updated ANN, production Nextcloud app and native client. Current
video is uniform sparse sampling, not full tracking. OCR is printed text,
language packs selectable; handwriting not validated. Real multi-million
inference and cross-hardware results and a comprehensive accuracy benchmark are
not established. Docker and CI definitions need successful builds and audits
on their target runners.

## Verification and dependency remediation

The initial measurements above used PyTorch 2.9.1 CPU / Transformers 4.57.6.
A fresh, isolated Python environment was installed and the real inference/API
tests exposed a NumPy boolean serialization bug, which was fixed. Dependency
audit identified outdated Transformers, PyTorch, pytest and setuptools; the
final dependency set upgrades to **PyTorch 2.16.0 CPU / Transformers 5.27.1 /
pytest 9.2.0 / setuptools 84.2.1**. The clean upgraded environment ran
**19/19 tests successfully**, including actual inference through multipart API,
tenant isolation, search, OCR and real FFmpeg decoding. `pip check` is clean.
The older measured quality numbers are tied to the earlier runtime, not
silently relabeled as results of the upgraded one. Current-runtime evaluation
is a separate result where available.

The final audit returned one unresolved advisory: Pillow 13.0.0
[CVE-2026-137940](https://www.cve.org/CVERecord?id=CVE-2026-137940) (ImageMath
signed integer division overflow, no fixed version reported). Visual never
calls ImageMath or user-controlled expression evaluation, so this specific
path is not expected to be reachable; that is source-level assessment rather
than exploit testing. Re-evaluate on every dependency update. CPU-suffixed
PyTorch is not recognized in the PyPI advisory database; checking upstream
PyPI version 2.16.0 separately returned no known vulnerabilities, not a
guarantee that the wheel is vulnerability-free. No production deployment or
formal release approval follows from this audit.

### Final-runtime re-evaluation (PyTorch 2.16.0 / Transformers 5.27.1)

Both the 48-image COCO diagnostic and the 37-image disjoint scene holdout
were rerun after remediation. At every tested COCO threshold the TP/FP/FN
counts were **identical** to the earlier runtime, including .75 precision
91.38% and recall 40.36%. Scene top-1/top-5, margin acceptance (25/25, 67.57%
coverage), and exact bilingual alias retrieval also matched. See
[coco-final-runtime.json](coco-final-runtime.json) and
[scenes-final-runtime.json](scenes-final-runtime.json).
Updated measured timings: detector median 1.846 s, p95 3.540 s; balanced
median 1.950 s, p95 3.196 s (11 warm images); first balanced inference
including model load 20.152 s; peak RSS 2,717,912 KiB (~2.59 GiB).
These uncontrolled shared-host measurements do not establish that the package
upgrade alone caused the latency change. Latest lightweight suite (after
durability/read-snapshot and CLI tests) 18/18; two actual inference tests
also passed on the upgraded runtime.
