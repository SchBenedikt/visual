# Official detection benchmark adapters

The existing [real event report](REAL_EVENT_GALLERY_REPORT.md) uses hand-selected
visible objects, not exhaustive annotations. Its matches are a useful discovery
diagnostic but **not** Precision, Recall or mAP. This benchmark uses the official
COCO/LVIS detection evaluators with their own ignore rules. It does not interpret
raw detector scores as calibrated probabilities.

## Reproducible COCO validation protocol

- Ground truth: [COCO 2017 validation](https://cocodataset.org/#download), official
  `instances_val2017.json`, including instance areas and `iscrowd` flags. The
  original archive (241 MiB) can be retrieved via the COCO S3 bucket over HTTPS:
  `https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip`.
- Frozen archive SHA-256: `113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268`.
  Extract only `annotations/instances_val2017.json`; SHA-256
  `e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`.
- Image IDs are selected uniformly without replacement from the sorted official
  validation IDs with Python `random.Random(seed)`. No category selection,
  visibility inspection or result-dependent filtering. Seed `20270101` and eight
  IDs frozen before inference: 6471, 109827, 218362, 231580, 243148, 335450,
  459887, 509258. None occurs in the committed earlier COCO diagnostic or runtime
  report. This is a holdout relative to previous repository diagnostics, not a
  guarantee that upstream training and model selection never used these images.
- Fetch only the corresponding original files from the same bucket at
  `https://s3.amazonaws.com/images.cocodataset.org/val2017/<12-digit-ID>.jpg`.
  Do not resize or modify inputs. Dimensions must match official annotations.
- Ground truth is not shown to inference. Exact 80-class COCO mapping derived from
  the stable taxonomy's `object_id`; additional recognized categories are
  counted separately as *unmapped*, not silently interpreted as true or false
  positives. Scene and material hypotheses without boxes are outside this
  detection benchmark. A low raw score still represents only model-specific
  evidence; ranking mixed sources is imperfect and not calibration.
- [Official COCO evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
  computes bbox AP over IoU 0.50–0.95, AP50/AP75, AR and official small/medium/large
  areas. The additional micro precision/recall at IoU=.50, fixed score threshold
  .50 and max 100 detections is derived from the evaluator's matches and ignore
  masks, including crowd regions. Undefined quantities are JSON `null`. AP on
  eight images is extremely noisy and does **not** represent full COCO val mAP;
  classes with no annotated objects in the selected images do not contribute to
  mean AP. This measures only the candidates actually emitted by the selected
  pipeline, not its raw unfiltered network outputs.

Install the optional evaluator in a separate environment (not a runtime
requirement): `python -m pip install pycocotools==2.0.10`. For example:

```sh
python -m scripts.evaluate_official --dataset coco \
  --annotations /path/instances_val2017.json --images /path/val2017 \
  --models ./models --sample 8 --seed 20270101 --threads 2 \
  --output ./local-coco-results.json
```

The default command runs the automatic application pipeline, with the verified
local weights already installed. An explicit `--detector-only` baseline is
available for experiments, not a user-facing recognition profile. The JSON
contains selected IDs, image and annotation SHA-256, full raw emitted records,
category mapping, unmatched ontology counts, timings, AP/AR and thresholded
micro P/R. Replay to compare official metrics without rerunning inference:

```sh
python -m scripts.evaluate_official --dataset coco \
  --annotations /path/instances_val2017.json --sample 8 --seed 20270101 \
  --predictions ./local-coco-results.json --output ./local-coco-replay.json
```

Add `--compare-evidence` on the newer automatic engine (or a frozen replay) to
score a second, explicitly separate subset containing `crop_supported` and
`cross_detector` detections. No model score is changed; candidates outside this
evidence subset remain in the raw results. This measures a filtering trade-off,
not calibrated reliability or an independently trained classifier.

The evaluator checks sample IDs and available annotation hashes on replay. Freeze the mapping and thresholds
before any measurement; do not tune against these eight examples. For
full-val evaluation, acquire all 5,000 original images and use `--sample 5000`.

### Baseline run

Baseline: application commit `23920eb2404871a17da7350ec757116c32f62e02`,
Apple Silicon M4 Pro, CPU-only, 2 PyTorch threads, RT-DETR + Grounding DINO +
SigLIP2 pinned weights. `pycocotools==2.0.10`. Eight images, 46 noncrowd GT
objects, 47 mapped candidates and 100 additional unscored (non-COCO) localized
candidates. The latter count is **not** a false-positive count. Result file SHA-256
`8f7b14fc3c7a2b0697ae3c47dc4ac1eade896077922d98f741694ae2c96c5d6b`;
canonical mapping SHA-256 (sorted JSON, compact separators)
`d989316aabcc8915bf6dfbbd1f299f06f2bd03b9923c90bff0dce0a49c98208e`.

| Metric | Baseline automatic |
| --- | ---: |
| AP (IoU .50–.95) | 0.54973 |
| AP50 / AP75 | 0.65893 / 0.61589 |
| AP small / medium / large | 0.66749 / 0.23795 / 0.69792 |
| AR100 | 0.55459 |
| Fixed P / R (IoU .50, score .50) | 0.85000 / 0.73913 |
| Fixed TP / FP / FN | 34 / 6 / 12 |
| Cold first image | 25.93 s |
| Warm median | 16.29 s |

Per-size fixed threshold results (TP/FP/FN): small 6/0/3, medium 15/1/6,
large 13/5/3. These strata use the official area ignore semantics. They are
small and unstable; do not conclude that small objects are generally easiest.

Input image SHA-256 and baseline actual inference wall time:

| COCO ID | SHA-256 | Seconds |
| ---: | --- | ---: |
| 6471 | `67fe4f0a7b71ecee846273d654bb8387c180229dc6c4a3060152aed0a776762f` | 25.93 |
| 109827 | `ffe1099692faa79018ca34fc32ab344d4117f3609692d8758a2feeb7c5543c2e` | 14.01 |
| 218362 | `61049627b034266483211b8563cdf6b0330644935e52b9bd314b560bd679f412` | 15.57 |
| 231580 | `f4c3efedc90249f7671736c8a1eb3446ff13446a7160ab8e3965ff16c760dd7c` | 16.29 |
| 243148 | `ed67c563c6203932c7d9c024b950b1347f79700324a2a187452f5cad62cff7e0` | 17.11 |
| 335450 | `c7a2792dca793ceaf05f97171d0f1c70800d6295099aebaff6dd0930382866bb` | 19.49 |
| 459887 | `91d4f983a969c27401423dcf207ce6982ddee5dd93a11a81f15b535c6508914f` | 15.73 |
| 509258 | `8ac0bda54a9d944586da32615c5de67d8dfeb629e83d27a6a07a718aabe8fd45` | 17.30 |

No images or annotations are redistributed in this repository. Full COCO
validation, official segmentation AP, and occlusion-specific accuracy are not
measured; COCO bbox labels do not provide an explicit occlusion-severity field.


### New automatic engine: frozen paired comparison

The same eight original bytes, ground truth, exact class mapping, and evaluation
thresholds were reused. The revised engine SHA-256 was
`a91237f80ccef39ddc7776fda4b37bff40115496a01ae87f07c9c821e8b8c968`
and its original raw result SHA-256 was
`851af3270dbef985bf4924b7026f0a3fe5b05ffbea26bb427deac294d73b101c`.
The new run used the same machine and 2 CPU threads, with pinned native
Florence-2-base (`00921df66db728a9ceb750f5eca43e5c203a2051`) and crop-level
SigLIP2 evidence enabled. SAM2 was installed but not invoked by this bbox
benchmark. The engine/mapping/thresholds were fixed before this run, with no
parameter fitting on the eight outcomes. The supported-only result is a subset
of exactly these new raw records, not another inference pass.

| Metric | Baseline raw | New raw | New supported-only |
| --- | ---: | ---: | ---: |
| AP (IoU .50–.95) | 0.54973 | 0.54973 | 0.42744 |
| AP50 | 0.65893 | 0.65893 | 0.50000 |
| AP75 | 0.61589 | 0.61589 | 0.46455 |
| AP small | 0.66749 | 0.66749 | 0.48333 |
| AP medium | 0.23795 | 0.23795 | 0.12617 |
| AP large | 0.69792 | 0.69792 | 0.56478 |
| AR100 | 0.55459 | 0.55459 | 0.42827 |
| Precision (score .50, IoU .50) | 0.85000 | 0.85000 | 0.87500 |
| Recall (score .50, IoU .50) | 0.73913 | 0.73913 | 0.30435 |
| TP (fixed threshold) | 34 | 34 | 14 |
| FP (fixed threshold) | 6 | 6 | 2 |
| FN (fixed threshold) | 12 | 12 | 32 |
| Mapped localized candidates | 47 | 47 | 19 |
| Additional non-COCO localized candidates, unscored | 100 | 103 | 11 |

**Raw COCO recognition did not improve on this tiny subset:** all measured
raw AP/AR and thresholded precision/recall values were unchanged. The new
cross-model/crop evidence gives users another inspection tool, not a
calibrated probability. Selecting only supported candidates removed four of
six official false positives but also removed twenty of the 34 matched
objects at the fixed threshold. Precision rose from 85.0% to 87.5%, whereas
recall fell from 73.9% to 30.4%. This is a material trade-off; retaining access
to the full raw candidate set is essential. Neither the support flag nor the
raw score alone is a reliable guarantee of object correctness.

Per-size supported fixed TP/FP/FN are small 3/0/6, medium 6/0/15 and large
5/2/11. Among all 150 localized candidates in the new run, 21 have
cross-detector evidence, 9 crop support, 77 candidate status, 17 contradicted
status, and 26 were not assessed by the bounded crop pass. These counts
include concepts outside the COCO ontology and are not correctness counts.

Official unmatched predictions at the fixed threshold include two person
boxes (IDs 231580 and 6471), two banana boxes (ID 459887), a potted plant
(ID 509258), and a dining table (ID 231580). The supported-only view still
retains both unmatched banana boxes (raw scores 0.5883 and 0.5315). Ground
truth misses include benches, skis, clocks and bowls; support-only also
excludes many person annotations. These are **official class/IoU unmatched
detections**, not visually verified claims that the objects are absent from
the source photographs. Out-of-taxonomy detections cannot be assessed for
precision from COCO annotations. The frozen replay reproduces all raw and
supported metrics exactly and reports bounded official unmatched box examples.

Actual full detection/semantic inference wall times, identical input IDs:

| COCO ID | Baseline (s) | New (s) |
| ---: | ---: | ---: |
| 6471 | 25.93 | 31.62 |
| 109827 | 14.01 | 21.65 |
| 218362 | 15.57 | 27.56 |
| 231580 | 16.29 | 36.72 |
| 243148 | 17.11 | 36.02 |
| 335450 | 19.49 | 23.32 |
| 459887 | 15.73 | 21.25 |
| 509258 | 17.30 | 22.74 |
| Cold first image | 25.93 | 31.62 |
| Warm median | 16.29 | 23.32 |
| Total inference time | 141.44 | 220.88 |

The new full process peak resident memory was 4.248 GB (4,248,469,504
bytes, macOS `ru_maxrss`); the earlier baseline did not record peak RSS in this
run. CPU timings include model load on the first input and may include other
local benchmark activity; they are not isolated throughput estimates. The
observed warm latency increase is real in these runs; this path is not a
real-time camera detector. A larger purpose-built evaluation remains necessary
for stable AP, actual open-vocabulary gains, and a well-defined occlusion test.


## LVIS: federated open-vocabulary evaluation

Use [LVIS v1.0 validation](https://www.lvisdataset.org/dataset) and a locally
installed official [LVIS API](https://github.com/lvis-dataset/lvis-api). Keep
`neg_category_ids` and `not_exhaustive_category_ids` intact. The adapter sends
predictions to `LVISResults` and `LVISEval` with a 300-detection cap; it uses the
federated evaluator rather than assigning false positives to every unannotated
category. Prepare and independently review an explicit JSON mapping from Visual
category IDs to integer LVIS category IDs before running. A mapping is required;
string similarity and generated captions are not accepted as ground truth.
LVIS has a much broader category ontology than COCO; missing mapped categories
are not ignored as ground-truth misses. For an official result, the full
validation split and category ontology must be evaluated using the dataset's
prescribed setup. Example:

```sh
python -m scripts.evaluate_official --dataset lvis \
  --annotations /path/lvis_v1_val.json --images /path/coco-images \
  --mapping /path/frozen-lvis-mapping.json --models ./models \
  --sample 8 --seed 20270101 --output ./local-lvis-results.json
```

**LVIS metrics: not measured.** The adapter requires an external compatible
installation of `lvis` and official annotations/images. The synthetic regression
ran against the official Git repository commit
`7d7f07def11da91f8b2710ce352c62a78fd5a7ad` using the current NumPy-compatible
source; a high-score unknown-category detection in an unverified image is
ignored (AP 1.0), while the same detection on an explicitly negative image
reduces AP to 0.5. This verifies adapter semantics, not LVIS dataset accuracy.
The old PyPI `lvis==0.5.3` uses removed `np.float` and is not recommended with
current NumPy. Use a separate evaluator environment and the tested official
revision. Empty predictions fail explicitly rather than
inventing a result from the library's nonempty-results prerequisite.

## Open Images: verified-label challenge adapter

Use the [Open Images Challenge dataset](https://storage.googleapis.com/openimages/web/challenge.html)
and [official TensorFlow challenge evaluator](https://github.com/tensorflow/models/blob/master/research/object_detection/metrics/oid_challenge_evaluation.py).
The exporter accepts frozen prediction records (`image_id` is the Open Images
ImageID) and an explicit Visual-category-to-official-MID JSON mapping. Review
this mapping against the release's class definitions before inference. It
writes challenge columns `ImageID,LabelName,Score,XMin,XMax,YMin,YMax` with
normalized coordinates. It does not guess the official hierarchy or collapse
unverified labels into negatives. It does not compute naive AP.

```sh
python -m scripts.evaluate_official --dataset open-images \
  --predictions /path/frozen-predictions.json --mapping /path/frozen-mids.json \
  --open-images-csv ./oid-predictions.csv --output ./oid-export.json
```

With official evaluator dependencies installed, prepare hierarchy-expanded
annotations and predictions exactly as required by the chosen challenge
release. Use the same frozen ImageIDs for bbox annotations, verified positive
and negative image labels, and predictions. Keep `IsGroupOf` and all relevant
flags. Run the official evaluator, not COCOeval, against that verified input:

```sh
python /path/models/research/object_detection/metrics/oid_challenge_evaluation.py \
  --input_annotations_boxes=/path/annotations-human-bbox.csv \
  --input_annotations_labels=/path/annotations-label.csv \
  --input_class_labelmap=/path/class-labelmap.pbtxt \
  --input_predictions=./oid-predictions.csv \
  --output_metrics=./oid-metrics.csv
```

**Open Images metrics and occluded-object precision/recall: not measured.**
The official `IsOccluded` flag can support further carefully designed
stratified diagnostics, retaining other valid objects as ignored rather than
misclassifying detections of them. The CSV export and coordinate order are
covered by a unit test; inference on the Open Images split, hierarchy expansion,
challenge evaluation and occlusion-stratified metrics require further work.
No claim is made that the exporter alone reproduces official challenge AP.

For the stricter frozen-split evaluator, quality targets, original-mask adapter, and
exact historical COCO replay, see [QUALITY_PROTOCOL.md](QUALITY_PROTOCOL.md).
