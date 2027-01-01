# Supervised verification of real detector proposals

This research experiment is a follow-up to the [oracle-region pilot](REGION_CLASSIFIER_PILOT.md).
The earlier supervised crop classifier improved classification when given perfect
annotation boxes, but replacing actual detector labels regressed localized
precision, recall and AP. This time the training targets are **predicted boxes**,
with real false positives and duplicate detections, not idealized annotations.
No external service is contacted during feature extraction or inference.

## Fixed protocol

- Use the existing pinned `detection-datasets/coco` validation shard at revision
  `cf0b22332314a937e9dc8a1957b21725430bb41d` and the checksum-verified COCO
  val2017 instance annotation mirror at revision
  `9e50abcdc1361852f34841af4939cbcd2d37c92f`. The exact hashes are checked by
  the script. COCO annotations: [COCO Consortium](https://cocodataset.org/),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); photos retain
  their individual licenses. Source images and weights are not redistributed.
- Freeze 140 training, 50 validation and 90 held-out test image groups using
  deterministic seed `20270103`. Exclude known earlier COCO IDs and all
  COCO/LVIS pilot image IDs, SHA-256 hashes and recorded 64-bit difference
  hashes. Where earlier image IDs are present in this shard, compute their
  actual image hashes/fingerprints too. Reject exact or <=4-bit dHash neighbors
  of previous or newly selected captures. This heuristic does not guarantee
  capture-group or foundation-model independence. The detector was pretrained
  on COCO and public validation images may have informed foundation-model
  selection; only the new supervised fitting/selection is independent.
  The actual manifest contains 280 unique image IDs and SHA-256 hashes,
  excludes 846 historical IDs, has zero exact hash overlaps with the two
  previous supervised pilots, and has a minimum dHash distance of 6 bits to
  those pilots and 10 bits between selected captures.
- A throughput-only attempt at a .20 proposal floor took 46.5 seconds for its
  first 10 images (286 proposals). Before any training labels or quality
  metrics were computed, reduce the budget from 180/60/100 images to 140/50/90
  and raise the proposal floor to .30. Restart with the same deterministic
  random seed. The decision was made solely to meet the CPU time budget, not
  from validation or test performance.
- Run the pinned global RT-DETR and SigLIP2 model weights locally. Keep every
  valid COCO candidate scoring at least .30; preserve original geometry and
  categories. Baseline AP uses the entire same pool, and operational baseline
  precision/recall use a fixed .50 detector-score threshold.
- Assign binary training labels using the actual official COCO evaluation's
  class-aware, one-to-one, score-ordered IoU >= .50 matches, including crowd and
  capped-detection exclusions. Distinguish unmatched proposals with a same-class
  overlapping annotation (duplicate), wrong-class overlapping annotation,
  partial/localization overlap and background or unannotated object. These
  latter categories are diagnostic explanations, not alternative ground truth.
- Fit regularized logistic ranking heads only on training groups. One head uses
  raw detector logit, frozen crop-to-class similarity and relative margin,
  category indicator, normalized geometry and higher-scoring overlapping-box
  evidence. The second additionally uses frozen region embeddings. Neither
  consumes a filename, image ID, annotation geometry or ground-truth label at
  prediction time.
- Compare predeclared logit blends (.25, .50, 1.0) and operational thresholds
  (.40, .50, .60) for both feature sets on validation only. The gate requires at
  least two additional true positives, non-decreasing precision, recall,
  small-object recall and official AP50:95. Choose the qualifying candidate
  with highest F1, then AP, then smaller learned weight. If no candidate passes,
  freeze the best nonqualifying candidate as a diagnostic only.
- As a negative control, independently choose a raw-detector-only operating
  threshold from .30/.40/.45/.50/.55/.60/.65/.70 using validation only,
  preferring the same quality gate and then F1. Freeze it before reading
  held-out detection rows. This distinguishes learned evidence gains from
  a simple threshold change.
- Save the head hash, selection hash and rule before held-out inference. Apply
  the identical gate on the independent test groups. AP uses the same proposal
  pool for both ranking methods; fixed-score matching uses each method's
  frozen threshold. No new or relabeled boxes are created by this experiment.
  A different rank score is not a calibrated probability. Even a successful
  global-detector pilot would require separate full-hybrid, open-vocabulary
  validation before changing production behavior.
- Compute paired image-group bootstrap percentile intervals for precision,
  recall and F1 and report per-image and per-category TP/FP/FN. Report ten-bin
  expected score/match error (ECE) and Brier diagnostics on all eligible
  candidates as descriptive agreement, not a certification of calibration.
  Measure a ground-truth-assisted one-to-one maximum-cardinality geometric
  and class-aware proposal-pool recall ceiling at IoU .50. This is an upper
  bound on the same fixed boxes, not an achieved inference score. Also report
  separate independently matched mask-area size strata to identify small-object
  geometric limits (not additive across strata). No statistical
  interval is a guarantee of wider population performance.

## Reproduction

Use the isolated CPU environment and pinned local `detector` and `semantic`
weights from the [prior experiment](REGION_CLASSIFIER_PILOT.md). Install
`pyarrow` and `pycocotools==2.0.11` alongside the inference extras. The exact
public source URLs and model revisions are documented in the prior report.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 \
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python -m scripts.train_proposal_verifier \
  --val val.parquet --annotations instances_val2017.json \
  --models models --out work/proposals --threads 6
python -m scripts.evaluate_proposal_threshold_ablation \
  --val val.parquet --annotations instances_val2017.json \
  --models models --trial work/proposals
python -m scripts.analyze_proposal_verifier \
  --annotations instances_val2017.json --trial work/proposals
python -m scripts.illustrate_proposal_verifier \
  --val val.parquet --annotations instances_val2017.json \
  --trial work/proposals --out work/proposal-illustrations
```

The checked-in exact prediction rows and CC BY 4.0 minimal bounding-annotation
subset can be independently re-evaluated without downloading images or model
weights: `python -m scripts.replay_proposal_verifier --archive docs/benchmarks`.
The official-evaluation CI job checks the fixed-score metrics, AP, paired
counts, intervals, score diagnostics and oracle ceilings using that replay.

The illustration script displays actual baseline detections, learned-ranked
predictions and official annotation rectangles. It deliberately selects the
largest F1 change, smallest F1 change and a dense case among eligible individually
licensed photos; these are illustrative, not a second independent sample.
Photos remain local with their individual source and license shown.

## Held-out results

The actual CPU run used PyTorch `2.16.0+cpu`, Transformers `5.27.1`, NumPy `2.3.5`, and 6 PyTorch threads. The frozen selection and head are identified by their SHA-256 digests in the exact report. The training sample produced 1,509 actual proposals:
- `true_positive`: 799
- `background_or_unannotated`: 278
- `wrong_class_overlap`: 63
- `localization_or_partial_overlap`: 246
- `same_class_duplicate`: 64
- `officially_ignored_or_capped`: 59

The validation-selected rule used compact score/context features, learned blend weight **0.50** and operational threshold **0.40**. Validation F1 was 70.77% → 71.84%; the predefined validation quality gate **failed**. The rule was then frozen before the held-out inference.

| Held-out operational / official metric | RT-DETR baseline | Learned reranking | Raw threshold control |
| :--- | :--- | :--- | :--- |
| Precision, IoU ≥ .50 | 86.68% | 82.78% | 83.19% |
| Recall, IoU ≥ .50 | 62.02% | 65.75% | 64.92% |
| F1 | 72.30% | 73.29% | 72.92% |
| False discovery rate | 13.32% | 17.22% | 16.81% |
| AP50 | 69.75% | 69.53% | 69.75% |
| AP50:95 | 56.65% | 56.37% | 56.65% |
| Small-object recall | 37.94% | 43.41% | 42.44% |
| Medium-object recall | 75.20% | 79.20% | 77.20% |
| Large-object recall | 87.73% | 88.34% | 88.96% |
| AP small | 35.42% | 34.92% | 35.42% |
| AP medium | 58.68% | 58.62% | 58.68% |
| AP large | 79.50% | 79.58% | 79.50% |
| True positives | 449 | 476 | 470 |
| False positives | 69 | 99 | 95 |
| False negatives | 275 | 248 | 254 |

The held-out quality gate **failed**. The table covers 90 previously unexamined image groups with 724 eligible annotated instances. Both methods used the same actual localized proposal boxes and categories; only scores/ranking changed. AP uses the entire common proposal pool, not just operating-threshold selections.

The raw detector threshold-only control selected **0.45** on validation before reading held-out proposals. Its predefined validation + test gate **failed**. It is included to avoid attributing ordinary threshold tuning to learned visual evidence. Its held-out F1 was 72.92% versus 73.29% for the learned verifier.

### Paired image-group uncertainty

- precision: -3.90 percentage points, paired 95% percentile interval [-6.40, -1.70] pp (10,000 valid resamples).
- recall: +3.73 percentage points, paired 95% percentile interval [+2.06, +5.31] pp (10,000 valid resamples).
- f1: +0.98 percentage points, paired 95% percentile interval [-0.38, +2.27] pp (10,000 valid resamples).

### Score/match agreement (not probability calibration)

- baseline: 862 eligible proposals, ten-bin ECE 9.51%, Brier 0.1377.
- candidate: 862 eligible proposals, ten-bin ECE 6.34%, Brier 0.1264.

### Proposal-pool recall ceilings (oracle diagnostics)

The fixed proposal geometry can cover at most 546/724 annotated objects (75.41%), even if every category were corrected using ground truth. Keeping the original categories reduces this generous one-to-one ceiling to 533/724 (73.62%). The gap identifies semantic/category errors; the remaining geometric gap requires better proposal generation, not score tuning. These are ground-truth-assisted maximum matching bounds, not achieved inference metrics.

For the 311 small mask-area targets, the independently matched geometric ceiling is 54.98% and the existing-category ceiling is 54.02%. Matching each size stratum separately is generous and the counts are not additive across strata.

The category-level results are in the paired analysis. The largest positive and negative TP changes on this fixed test sample are:

- person: TP +16, FP +12.
- bowl: TP +3, FP +1.
- cup: TP +3, FP -1.
- banana: TP +2, FP +0.
- car: TP +2, FP +1.
- dining table: TP -1, FP +0.
- book: TP -1, FP +0.
- backpack: TP -1, FP +0.

### Runtime and limitations

Feature extraction took 528.3 s (training), 124.8 s (validation), and 214.2 s (held-out test). Peak process RSS was 3.39 GiB. Model/text-feature loading, fit and official evaluation overhead are not included in these split inference times.

The experiment only verifies global RT-DETR proposals. It cannot recover an object not proposed at the .30 floor or repair mislocalized geometry, and it does not measure open-vocabulary recognition, pixel masks, OCR, relation accuracy or occlusion severity. No production default or user-facing frontend changed. The 96% goals remain **unmet** and a failed quality gate is not presented as an improvement. Even a passing pilot is only evidence for a subsequent independently tested full-hybrid integration.

Machine-readable actual artifacts:

- [Exact frozen image selection](benchmarks/proposal-verifier-selection.json)
- [Exact actual report, including selected validation and held-out metrics](benchmarks/proposal-verifier-report.json)
- [All validation candidate metrics](benchmarks/proposal-verifier-validation-candidates.json)
- [Paired image/category counts, intervals and score bins](benchmarks/proposal-verifier-paired-analysis.json)
- [Actual compact paired held-out prediction rows](benchmarks/proposal-verifier-test-rows.json)
- [Threshold-only negative control](benchmarks/proposal-verifier-threshold-control.json)
- [Actual illustrative example selection and source provenance](benchmarks/proposal-verifier-illustrations.json)

## Decision and next controlled experiment

No verifier is promoted. The raw threshold-only control produces most of the
observed F1 gain; the learned rank adds only 0.36 percentage points over that
control while lowering precision and official AP. Its paired F1 interval also
includes zero. Better empirical score/match agreement is useful evidence but
not enough to certify the detector or label raw scores as confidence probabilities.

The 75.41% geometry-only and 54.98% small-object geometry ceilings apply **only
to the fixed global RT-DETR proposal pool at the .30 floor in this 90-image
sample**, not the complete Visual pipeline, which also includes tiling and
open-vocabulary branches. Even a perfect classifier on these fixed global
boxes could not reach the 96% objective. A better next independent study is
paired global vs actual adaptive tiling/multi-scale proposal coverage on fresh
excluded image groups, followed by open-vocabulary source proposals and
source-aware hard-negative learning. Measure geometric and class-aware pool
ceilings, official precision/recall/F1/AP, duplicate rates and small-object
recall before selecting any default change. Do not select settings on the
held-out images in this report.

The benchmark card on the Accuracy and Performance pages is regenerated from
the actual checked-in report and paired diagnostics using
`python -m scripts.summarize_proposal_verifier`. It explicitly distinguishes
research results from production accuracy. The three real paired-photo
illustrations are reproducible locally; their source and license metadata are
archived, but the original dataset photographs are not committed.

### Actual benchmark interface and verification

![Actual Streamlit research benchmark view](assets/screenshots/proposal-verifier.jpg)

Captured from the real loopback-only Visual API and Streamlit frontend using
an isolated empty demo tenant. The rendered card contains the measured values
and the failed-gate warning; no production tenant or private data was accessed.
The local non-inference suite passed 165 tests (3 skipped, 3 inference tests
deselected), the focused official-evaluation suite passed 43 tests (2 skipped),
and the three actual packaged research-card tests passed. The independent
archive replay reproduced all official metrics, paired counts, intervals,
score-match diagnostics and oracle ceilings from 90 images and 736 bounding
annotations, including ignored crowd annotations, without running inference.
