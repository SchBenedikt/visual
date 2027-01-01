# Adaptive detail proposal generation — controlled research

This experiment addresses the geometric ceiling measured in the
[real-proposal verifier pilot](PROPOSAL_VERIFIER.md). Re-ranking the same
boxes cannot recover an object that was never proposed. The new candidate
actually performs additional localized detector inference. It is not a new
user-facing quality setting and does not change the production pipeline.

## Frozen protocol

- Compare the pinned RT-DETR R50 global pass, the existing automatic uniform
  tile planner and class-aware fusion, and an **add-only** adaptive detail
  candidate built on the identical uniform baseline.
- Existing uniform planning is replayed with the production .45 trigger
  (no primary object, small/uncertain rows, high-resolution input; default
  tile size 384, overlap .2, pass budget 4 or 9). For official comparison both
  pipelines retain raw .30 proposals and evaluate at an identical fixed .50
  operating threshold. AP is measured on the pool truncated at .30; this is
  not full untruncated COCO model AP, nor a benchmark of the entire Visual
  product (semantic verification, open vocabulary, OCR, masks and other
  stages are outside this closed-detector experiment).
- Plan at most two separate hotspots using bounded 256-pixel-raster local
  grayscale gradient density (60%) and small/uncertain global proposal
  centers (40% capped). Candidate windows are sized to at most 256 source
  pixels (enlarged only to honor the bounded coverage grid; minimum nominal
  128), with .25 overlap and up to 16 spatial candidates.
  Choose the two most distinct hotspots (IoU < .15), each with an expanded
  1.30× same-center view. No annotation or hidden test label enters planning.
- Perform at most four additional original-image crop passes, reusing an
  exact already-inferred crop; count each actual unique pass once. Resized
  detector input comes from the original raster, not an already-downscaled
  thumbnail. Require the fine-view candidate and its expanded-context
  counterpart to have the same class and IoU ≥ .50, neither truncated at
  an internal edge. Retain the fine view's original box and original raw
  detector score. The two crop results are correlated evidence from one
  model, **not independent model votes or calibrated confidence**.
- Preserve the original baseline predictions exactly. Class-aware IoU ≥ .50
  suppression omits new duplicates of the baseline or previous added rows.
  Different labels are not treated as identical simply because they overlap.
  Never increase or average confidence scores. The raw additional proposal
  pool is also recorded, before cross-view acceptance, to diagnose geometry.
- Freeze 24 validation and 48 held-out test groups with seed 20270104,
  before inference. Exclude all known earlier COCO IDs and prior explicit
  COCO/LVIS sample IDs, image hashes and 64-bit difference hashes, including
  the 280 image groups from the real-proposal verifier. Re-screen actual
  previous image bytes where present in the pinned validation shard.
  Reject any exact match or ≤4-bit dHash neighbor. Result: 1,126 excluded
  historical IDs, 72 unique new image IDs and SHA-256 hashes, minimum dHash
  distance of 14 bits to the prior screened set and 16 bits within the
  selected set. This heuristic does not guarantee capture-group or
  foundation-model independence: the detector was trained on COCO.
  There is no new fitting; the fixed evaluation rule is not changed after
  validation or holdout.
- Gate on validation and holdout separately: at least two additional true
  positives, non-decreasing precision, overall recall, small-object recall
  and official AP50:95. If validation fails, still evaluate the frozen
  holdout as a diagnostic; do not select a new candidate or tune thresholds.
  Even if both pass, production remains unchanged pending a representative
  full-hybrid, open-vocabulary validation.
- Report official COCO class-aware one-to-one fixed-score matches, including
  crowd exclusions, AP/AR by size, paired group-bootstrap intervals, and
  ground-truth-assisted maximum-cardinality geometric/class-aware proposal
  ceilings at IoU ≥ .50. The ceiling is an upper bound on the same recorded
  proposal pool, not achieved inference accuracy or a calibrated score.
  Raw ceilings count only unique actual crop passes and may generously match
  duplicate proposals to different nearby targets. Occlusion severity and
  Mask AP are not measured by this box-only experiment.

Inputs and annotation licensing are identical to the pinned public validation
sources in [the previous protocol](PROPOSAL_VERIFIER.md). No user photos, source
weights, image data or personal library data are redistributed.

## Reproduction

Use the existing pinned local `PekingU/rtdetr_r50vd` detector and public
val2017 Parquet/instance annotation files, verified against their recorded
SHA-256 digests. Inference is offline and safetensors-only.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=2 \
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 python -m scripts.evaluate_adaptive_proposals \
  --val val.parquet --annotations instances_val2017.json \
  --models models --out work/adaptive-proposals --threads 6
python -m scripts.replay_adaptive_proposals --archive docs/benchmarks/adaptive-proposals
python -m scripts.illustrate_adaptive_proposals \
  --val val.parquet --annotations instances_val2017.json \
  --trial work/adaptive-proposals --out work/adaptive-illustrations
```

The archive contains frozen predictions, exact selected ID/annotation subsets,
paired counts and recorded timing rows. Official replay independently
recomputes metrics without model weights or image pixels. Timings are the
recorded wall-clock values from the actual run; candidate time includes the
shared baseline computation plus adaptive planning and new inference. It is
not a second separately timed production invocation.

Illustrations are selected deterministically after the test: largest F1
change, smallest F1 change and a dense case among eligible individually
licensed public images. The separate largest raw geometry-oracle change is
selected from the held-out sample; if its individual photo license is
restrictive, only the actual archived bounding-box coordinates are drawn on
a neutral raster, without its photograph. These are illustrative, not a second independent
sample. Source image adaptations are rendered only to a local output directory
with individual photo source/license shown; do not redistribute them without
the individual image-license requirements. All main predictions at the fixed
operating threshold are shown, including remaining errors.

## Measured results

Validation contained 24 image groups with 168 eligible objects. The frozen
candidate failed the validation gate: global+uniform baseline and adaptive
candidate both produced 96 TP, 47 FP and 72 FN (67.13% precision, 57.14% recall,
61.74% F1) at .50. Official AP50:95 increased from 57.33% to 57.52%, but there
were no additional operational true positives. The raw additional detail pool
contained 578 proposals, 108 fine-view candidates had corroboration, and only
seven nonduplicate rows were added; none changed the .50 operating point.

The validation geometric oracle increased from 76.19% to 80.36% across the
raw baseline/additional pools (small-object oracle 55.00% to 62.50%). The
accepted pools increased from 73.81% to 74.40%. This separates genuine new
candidate geometry from the strict corroboration and duplication filters,
which retained little of the potential gain. Validation used 70 baseline
passes versus 166 candidate passes (46.96s versus 108.09s total; median
2.03s versus 4.79s per image). As predeclared, the same unmodified candidate
continues to the held-out diagnostic.

### Held-out official results

The separate 48-image held-out sample has 336 eligible instances, including
157 small, 104 medium and 75 large objects. The actual CPU environment used
PyTorch 2.16.0+cpu, Transformers 5.27.1, NumPy 2.3.5 and six inference threads.

| Fixed operating threshold .50 / official IoU ≥ .50 | Global only | Existing uniform baseline | Adaptive detail candidate |
| :--- | ---: | ---: | ---: |
| Precision | 84.17% | 78.38% | 77.85% |
| Recall | 64.88% | 69.05% | 69.05% |
| F1 | 73.28% | 73.42% | 73.19% |
| False discovery rate | 15.83% | 21.62% | 22.15% |
| TP | 218 | 232 | 232 |
| FP | 41 | 64 | 66 |
| FN | 118 | 104 | 104 |
| Small-object recall | 45.86% | 54.14% | 54.14% |
| Medium-object recall | 77.88% | 79.81% | 79.81% |
| Large-object recall | 86.67% | 85.33% | 85.33% |
| AP50 (pool truncated at .30) | 67.23% | 68.18% | 68.21% |
| AP50:95 (pool truncated at .30) | 54.48% | 54.58% | 54.61% |
| AP small | 24.97% | 31.08% | 31.08% |
| AP medium | 62.45% | 61.15% | 61.14% |
| AP large | 79.34% | 73.32% | 73.63% |
| AR100 | 58.21% | 60.69% | 60.80% |

The held-out gate failed the additional-TP and non-decreasing-precision
criteria. There were two additional false positives, one `person` and one
`skis` detection, and no new operational true positives. AP rose by only
0.027 percentage points on the truncated pool at lower scores; that does not
constitute an operational quality improvement. The 96% precision/recall/F1
and 90% small-object recall development goals remain unmet.

The paired 10,000-image-group bootstrap of adaptive minus uniform gives
precision −0.526 percentage points (95% sample percentile interval −1.344 to
0.000), recall 0.000 (0.000 to 0.000) and F1 −0.232 (−0.620 to 0.000).
These are descriptive intervals of the selected sample, not guarantees of
population-wide performance. Score/match ECE on the eligible proposal pools
was 0.1064 → 0.1098; raw detector scores are not certified probabilities.

### Geometric proposal ceiling and failure diagnosis

Each row below is a ground-truth-assisted maximum-cardinality bipartite
matching at IoU ≥ .50. Each proposal is matched to at most one annotated
instance. Class-aware matching additionally requires the exact COCO class.
The ceiling is deliberately generous and is **not the achieved recall**.

| Held-out proposal pool | Geometry-only ceiling | Class-aware ceiling | Small geometry-only ceiling |
| :--- | ---: | ---: | ---: |
| Global detector (.30) | 264/336 (78.57%) | 260/336 (77.38%) | 99/157 (63.06%) |
| Existing uniform raw pool | 284/336 (84.52%) | 279/336 (83.04%) | 116/157 (73.89%) |
| Adaptive raw additional pool | 289/336 (86.01%) | 285/336 (84.82%) | 120/157 (76.43%) |
| Existing uniform accepted pool | 279/336 (83.04%) | 273/336 (81.25%) | 114/157 (72.61%) |
| Adaptive accepted pool | 280/336 (83.33%) | 274/336 (81.55%) | 114/157 (72.61%) |

Additional inference did recover some geometrically useful proposals: five
more possible one-to-one geometric matches overall and four more small
matches in the raw pool, plus six more class-aware matches overall. But
1,044 extra raw proposals produced only 206 corroborated fine-view rows and
nine nonduplicate additions to the accepted pool; just two additions
crossed the unchanged .50 operating threshold, both false positives. The
accepted small-object ceiling did not move. This is stronger evidence that
the strict two-view corroboration/removal rule discards most potentially
useful detail, not evidence that increasing detector confidence or lowering
a threshold would solve the problem. Raw geometry also remains far short of
the universal 96% goal. Earlier pilot ceilings used separately selected
images; direct percentage comparisons to those pilots are not justified.

The validation and held-out gates **both failed**. Do not enable this
candidate in the production pipeline. The checked-in experiment allows
others to reproduce the rejection rather than repeat a costly failed
optimization.

### Resource cost

| Recorded held-out CPU timing | Existing uniform | Adaptive |
| :--- | ---: | ---: |
| Actual detector passes | 166 | 358 |
| Total shared baseline / total candidate time | 99.59 s | 214.51 s |
| Median per image | 2.58 s | 4.74 s |
| P95 per image | 3.50 s | 5.97 s |

The actual experiment process peaked at 2.30 GiB RSS including its model,
public image table and evaluation; this is neither standalone production
RSS nor an incremental candidate-memory measurement. No GPU or macOS MPS
speed claims are made.

### Next independent investigation

Evaluate a stronger local proposal generator or train a conservative semantic
validator on **real** newly generated crop proposals, including localization
failures, duplicates, wrong-class matches and false positives. Freeze new
training, validation and independent test groups excluding this sample and
all prior selected groups. Compare against both the existing uniform baseline
and its raw proposal ceiling; the target is to retain genuine small-object
proposals without adding unsupported detections. No thresholds or
corroboration cutoffs should be tuned using this experiment's holdout. The
same candidate should not be retried merely to obtain a better-looking
confidence number. The open-vocabulary, segmentation, occlusion and full
hybrid production evaluation remain separate requirements.

Exact measured rows, timing records, minimal licensed annotations and replay
manifest are in [the adaptive proposal archive](benchmarks/adaptive-proposals/).
The local illustration manifest identifies the selected public-source example
IDs and their licenses; reproduce actual paired images with the command
above rather than using fabricated or cherry-picked claims.

The actual example cases illustrate different limits:

- COCO #325114 has no improvement; the visually plausible table/bowl are
  **not** annotated in COCO for this image, so they count as official unmatched
  predictions. Unmatched predictions are not automatically semantic
  hallucinations. Closed COCO labels cannot establish universal recognition.
- COCO #426836 regresses: the added magenta person proposal (raw score 0.763)
  is an overly long box spanning the person and their reflection. The official
  sample's two true positives remain the same; false positives increase from
  three to four. A high score alone is not proof of correct localization.
- COCO #384666 is a dense skiing image. Both methods have nine true positives,
  three false positives and five misses; distant people/skis remain difficult.
- COCO #474452's actual archived raw proposal geometry gains one maximum
  geometric match (10→11 of 14) and two class-aware matches (9→11). Its
  restrictively licensed photo is not shown: the comparison uses only actual
  proposal and CC BY 4.0 annotation box coordinates on a neutral raster. Extra
  raw proposals are magenta and are not an accepted detection result.

Photographs and derived comparison images remain local; the repository only
includes exact public-source attribution metadata and the replayable boxes,
not the images.
