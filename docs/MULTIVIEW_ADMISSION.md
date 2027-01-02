# Learned proposal admission and stronger localization research

**Research only.** The production engine currently cannot demonstrate the stated
90–99% Precision, Recall or F1 objectives. A fixed-score COCO test on a restricted
closed-category branch is not a measurement of universal recognition, and passing
an experimental gate is not proof of attaining those targets. No additional
runtime model or user-selectable quality mode is enabled by this study.

## Why a new approach is necessary

The [supervised global-proposal verifier](PROPOSAL_VERIFIER.md) measured a
75.41% geometry-only and 54.98% small-object geometry oracle on its fixed raw
RT-DETR proposal pool, far below the development target. The following
[adaptive proposal study](ADAPTIVE_PROPOSALS.md) demonstrated additional raw
geometry (held-out 86.01% overall and 76.43% small), but its hard two-view
corroboration accepted few useful candidates. The
[complementary DINO study](COMPLEMENTARY_DINO.md) generated four extra operational
true positives and eleven false positives on a different held-out sample.
These experiments do not establish that confidence adjustments, unconditional
model-unions or additional correlated crops solve the problem. The original
production strong RT-DETR path, specialized OWLv2 and Grounding DINO sources,
Florence/SigLIP hypotheses, SAM segmentation, OCR, API, tenant isolation, search,
and job processing remain unchanged in this research.

Two predeclared experiments specifically target the observed remaining limits:

1. **Learning instance admission from actual multiview proposals.** Additional
   full-coverage overlapping detail crops preserve more original pixels; a
   compact supervised rank head considers raw score, image-relative shape and
   area, native source, crop edge/truncation, distinct corroborating views,
   same-class containment and competing-class overlap. No detector probability
   is fabricated. This replaces a fixed two-crop vote within the experiment,
   not production. Learn from real predicted boxes and their official
   class-aware duplicate/background/localization errors, not perfect annotated
   object crops. Unlike the prior global verifier, this is trained on the
   expanded multiscale candidate pool and does not require the SigLIP crop
   embedding model resident simultaneously. It cannot change a predicted class
   or create a missing box; those constraints are measured by the oracles.
2. **A different native geometry model rather than another union of correlated
   scores.** Compare an official RF-DETR-Large checkpoint with the same RT-DETR
   baseline on identical frozen images, first as an ordinary global detector
   and then with the same bounded uniform planning. Select a replacement only
   using validation, not test. This is a new DINOv2-based proposal generator,
   not additional Grounding DINO prompt voting. No native score is presented as
   a calibrated probability. Its COCO-only label space does not solve open-set
   recognition or the full hybrid pipeline on its own.

## Protocol and model custody

- Exact pinned public `detection-datasets/coco` validation shard and official
  annotation mirror hashes from the previous experiments. COCO Consortium
  bounding annotations are CC BY 4.0; source photos retain their individual
  licenses. Original image bytes and model weights are not committed.
- Frozen seed `20270106`: 64 training, 24 validation, 40 held-out image groups.
  Exclude all known earlier selected/excluded IDs, exact image SHA-256 and
  recorded dHash references from the previous classifier, verifier, adaptive
  and complementary-DINO studies. Screen all historical IDs present in the
  pinned image shard and reject new captures within four dHash bits of any
  previous/selected image. This is a modest reproducible image-group sample,
  not representative of all real-world scenarios or independent of the
  foundation models' COCO training/public validation exposure. Do not select
  subsequent candidates on these held-out images.
- Predeclare the proposal floor .30 and baseline operational threshold .50.
  Existing uniform tile plan reproduced from `evaluate_adaptive_proposals.py`.
  Candidate adds a full-coverage 224-pixel target grid, 25% overlap and at most
  six additional passes, subject to image geometry; no duplicate crop passes.
  Use the existing class-aware fusion, preserve exact native geometry and
  category for every kept proposal. The raw candidate pool remains archived,
  including rejected/duplicate geometry, so fusion losses are measurable.
- Fit the L2-regularized logistic head on **training groups only**, with
  official COCO class-aware one-to-one fixed IoU ≥ .50 labels, crowd and
  capped-detection exclusions, not object-level random splitting. It consumes
  14 native evidence/geometry measurements and 80 category indicators. It
  cannot consume image names, IDs, ground-truth geometry, or annotation data
  during prediction. Distinct views from one model are correlated evidence.
- On validation compare learned-logit blend weights .50 and 1.0 at fixed rank
  threshold candidates .40/.45/.50/.55/.60. Independently select a raw-score
  operating point on **the identical expanded pool** from the same five
  thresholds. This negative control separates added geometry, ordinary
  threshold adjustments and learned evidence. Select among qualifying rules
  using highest F1, then AP, then smaller learned weight. A rule that fails
  validation is frozen unchanged as a diagnostic only. Gate: at least two
  extra true positives, non-decreasing precision, overall recall, small-object
  recall and official AP50:95. Freeze head and selection hashes before any
  held-out detector inference; apply the same gate to held-out results.
- The independent RF-DETR comparison was also frozen before any of the new
  validation/test metrics were observed. Its candidate is selected on the
  same 24 validation groups from global vs uniform native RF-DETR and rank
  thresholds .40/.45/.50/.55/.60/.65. Evaluate both view sources at .50 as
  diagnostics, plus the frozen selection. No test threshold tuning, pooled
  test fitting or score/box inflation. Both experiments can be compared on the
  same 40 held-out groups because both protocols were frozen before their
  validation and test outcomes; these are paired comparisons, not two
  statistically independent test datasets.
- Official COCO score-ordered matching with crowd handling and AP/AR by size;
  AP is restricted to the proposal pool truncated at .30. Report exact
  per-image and per-category TP/FP/FN, paired image-group bootstrap percentile
  intervals, actual inference time and process RSS. Oracle coverage uses
  ground-truth-assisted maximum cardinality one-to-one matching, with and
  without exact category; size strata are independently matched. These are
  generous geometric ceilings, not achieved inference recall. The score/match
  diagnostics are descriptive ECE/Brier agreement, **not** calibrated
  uncertainty certification. Occlusion, mask AP, OCR, arbitrary rare classes,
  semantic parts, actual 40-megapixel native analysis and full hybrid behavior
  require separate labeled data and are not demonstrated by this trial.

### Exact official RF-DETR checkpoint and alternatives considered (2027-01-02)

- [Official `Roboflow/rf-detr-large` model card](https://huggingface.co/Roboflow/rf-detr-large/tree/f62f7dd5252b61097cbace33886045816dadbde9), Apache-2.0 metadata. The
  [upstream size-specific licenses](https://github.com/roboflow/rf-detr#license)
  independently list Nano–Large detection and all segmentation sizes as
  Apache-2.0, unlike XL/2XL detection under the separate commercial Platform
  Model License. No restricted XL checkpoint is downloaded. Upstream table
  advertises 56.5 box AP for their contemporary Large variant; this is a
  published model-family claim, not our pinned checkpoint's measured score.
  Native `transformers` RF-DETR support is already provided by the project's
  pinned runtime. Exact official checkpoint SHA-256
  `1ec604598aea748627eb5755a9989f3c80839fc7fb977a91bfba107ee76fcd7d`
  (135,795,376 bytes). Use local-only native auto model, `trust_remote_code=False`,
  `use_safetensors=True`; never download Python code during inference.
- [H2-DETR (December 2026)](https://github.com/Intellindust-AI-Lab/H2-DETR)
  and [paper](https://arxiv.org/abs/2612.14489) are promising for small-object
  features. The authors report 61.0 box AP for X with Objects365 pretraining,
  but that exact checkpoint is explicitly not released; their available
  COCO-only X is reported at 59.0 AP. New architecture and exact model/dataset
  licensing would require independent review, and no such inference is
  claimed here. [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) now
  points to a separate license and commercial inquiry path. Do not introduce
  those weights merely because published model-family AP is higher.
- [RT-DETRv4](https://github.com/RT-DETRs/RT-DETRv4) exports a distilled
  student, but independent checkpoint verification, data/teacher-weight
  terms and a secure runtime conversion are still needed. [D-FINE](https://github.com/Peterande/D-FINE)
  explicitly caveats its Objects365-derived checkpoint clearance. Earlier
  direct D-FINE-X replacement lost precision despite AP gain, so this is not
  repeated unchanged. [SAM 3](https://github.com/facebookresearch/sam3)
  supports text/image-prompt concept segmentation, but its custom model
  license, checkpoint access and substantially larger memory profile require
  separate review. [YOLOE](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yoloe.md)
  is another open-vocabulary prompt/proposal source; check code and weight
  terms and avoid introducing a new runtime until measured. None is claimed
  as verified Visual performance.

### Reproduction

Use the existing test environment `torch==2.16.0+cpu`,
`transformers==5.27.1`, NumPy and PyArrow, `pycocotools==2.0.11`, and original
pinned source files and model manifests from the preceding study. Prepare
local raw image files in a bounded streaming pass before loading Torch. This
prevents Arrow and the model competing for memory on CPU-only machines.

```bash
python -m scripts.train_multiview_admission --val val.parquet \
  --annotations instances_val2017.json --captures work/multiview-captures --prepare-only
python -m scripts.evaluate_rf_detr --captures work/multiview-captures \
  --out work/rf-detr-comparison --freeze-only
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2 \
python -m scripts.train_multiview_admission --val val.parquet \
  --annotations instances_val2017.json --models models \
  --captures work/multiview-captures --out work/multiview-admission --threads 2
# Run one detector at a time; RF-DETR official exact revision and SHA above.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2 \
python -m scripts.evaluate_rf_detr --captures work/multiview-captures \
  --out work/rf-detr-comparison --baseline-trial work/multiview-admission \
  --model models/rf-detr-large --threads 2
python -m scripts.illustrate_multiview_admission --captures work/multiview-captures \
  --annotations instances_val2017.json --trial work/multiview-admission \
  --attribution docs/benchmarks/multiview-admission/photo-attribution.json \
  --out work/multiview-illustrations
```

The first in-memory inference attempt exited 137 after three training-only
images, before any metrics were computed. The first preparation restart also
ran out of RAM. Streaming preparation reproduced the **identical** selection
SHA `e174c2e3b744ad57076ee00c0703fcd9c2cdeea8f1ae84f363ae046f25bc9e1b`
byte-for-byte, with approximately 20 MB exact selected source bytes. CPU
threads reduced to two solely to fit the resource limit. No quality, parameter,
selection or test-driven threshold changes were made. Incremental atomic
per-image prediction checkpoints support exact `--resume` of the same frozen
protocol; an existing frozen head or validation choice must match before
held-out inference can continue. Retain the report of failed resource attempts,
but do not merge partial benchmark outputs into complete metrics. Model
checkpoints and source photo bytes remain local.

## Measured multiview admission results

The selected learned blend (weight .50, rank threshold .45) passed its
predeclared point gate on **both** validation and held-out groups. The independent
raw-score control on the exact expanded proposal pool (rank .55) did not pass
validation and remained diagnostic. The current engine has not been replaced.

| Held-out operating metric (40 images, 241 eligible instances) | Existing uniform RT-DETR | Raw control | Learned multiview |
|---|---:|---:|---:|
| Precision at IoU ≥ .50 | 76.54% | 77.54% | 78.42% |
| Recall at IoU ≥ .50 | 77.18% | 75.93% | 78.42% |
| F1 | 76.86% | 76.73% | 78.42% |
| Small-object recall | 68.27% | 66.35% | 73.08% |
| True positive / false positive / false negative | 186 / 57 / 55 | 183 / 53 / 58 | 189 / 52 / 52 |
| False discovery rate | 23.46% | 22.46% | 21.58% |

| Official COCO score-ordered metric (proposal floor .30) | Baseline | Learned |
|---|---:|---:|
| AP50 | 84.17% | 84.93% |
| AP50:95 | 67.44% | 68.81% |
| AP75 | 71.30% | 73.04% |
| AP small | 61.39% | 61.32% |
| AP medium | 70.59% | 72.00% |
| AP large | 80.92% | 78.35% |
| AR100 | 73.01% | 73.39% |

Validation used 24 images/220 eligible instances: precision 78.19→80.54%,
recall 66.82→67.73%, F1 72.06→73.58%, small recall 45.56→50.00%, and
AP50:95 60.44→62.09%. Training used 64 capture groups/1,094 proposals;
928 were eligible for logistic fitting: 341 matched, 329 background or
unannotated, 201 localization/partial overlaps, 48 wrong-class overlaps and
9 duplicates. The remaining 166 were officially ignored/capped.

On held-out images, the *raw* candidate geometry oracle was 93.36% (baseline
91.70%), same-class oracle 91.70% (baseline 90.04%), and small-object geometry
oracle 90.38% (baseline 87.50%). After class-aware fusion these ceilings decrease
to 90.46%, 89.21% and 88.46% respectively. Next-generation improvements must
recover real proposal/class coverage and avoid fusion suppression of distinct
instances, while explicitly measuring false positives from unannotated classes.
This oracle is not actual recall. Even the most generous raw geometry oracle
remains below the 96% objective.

Paired image bootstrap intervals (10,000 resamples) for changes in percentage
points: precision +1.88 [0.00, +3.50], recall +1.24 [-1.59, +3.94], and F1
+1.56 [-0.22, +3.11]. These data do not establish population-level superiority.
Descriptive rank/match ECE fell from .1412 to .1027 and Brier disagreement from
.1473 to .1048; the candidate sets differ, so neither is proof of calibrated
probabilities. The AP reduction for large objects and the remaining 52 false
positives and 52 missed instances are important negative results.

CPU-only, two threads, warm per-image median baseline 6.29 s → 14.14 s; P95
8.28 → 17.20 s; total 189.78 → 520.57 s; 132 → 364 model passes. The measured
candidate runtime includes shared baseline work, and process peak RSS was
approximately .78 GiB after bounded streaming. This is not a GPU, MPS, full
hybrid, streaming-video or end-to-end application performance measurement.

The reproducible archive contains row-level predictions, positional errors,
category and per-image counts, diagnostic bins, annotations, frozen model
manifest and fitted head. Re-run the archived computations without downloading
weights or images:

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.replay_multiview_admission docs/benchmarks/multiview-admission
```

The licensed actual before/after panels use the source photographs attributed
in `photo-attribution.json` (Nick Doty, *Kite drags car!*, and Bryan Nguyen,
*feeling happy with birds*, both CC BY 2.0). Their original source pixels are
not included in this repository. Where individual photograph attribution
could not be verified, the illustration command generates neutral coordinate
diagrams from the actual annotations and predictions, rather than a mock
photograph. Dense examples preserve visible errors, not just successes.

## Measured native RF-DETR replacement results

The frozen global RF-DETR rank cutoff .40 improved the point metrics but
**failed the predeclared AP gate on both validation and test**. It is not a
production replacement. Native RF-DETR uniform and global .50 rows are
predeclared diagnostics, not post-test alternative selections.

| Held-out metric (same 40 capture groups/241 instances) | Existing uniform RT-DETR | RF global .50 | RF uniform .50 | Frozen RF global .40 |
|---|---:|---:|---:|---:|
| Precision | 76.54% | 87.63% | 81.14% | 81.97% |
| Recall | 77.18% | 70.54% | 76.76% | 79.25% |
| F1 | 76.86% | 78.16% | 78.89% | 80.59% |
| Small recall | 68.27% | 60.58% | 70.19% | 75.96% |
| AP50:95 | 67.44% | 66.99% | 68.37% | 66.99% |
| TP / FP / FN | 186 / 57 / 55 | 170 / 24 / 71 | 185 / 43 / 56 | 191 / 42 / 50 |

Validation: the frozen RF global candidate reached 85.47% precision, 69.55%
recall, 76.69% F1 and 52.22% small recall versus 78.19%, 66.82%, 72.06% and
45.56% respectively for RT-DETR; nevertheless AP50:95 was 55.23% versus
60.44%. The frozen threshold remains diagnostic. Held-out paired bootstrap
F1 delta +3.73 percentage points, 95% interval [-1.14, +8.32]. RF global
geometry/class oracle 85.48%/84.23%, small geometry ceiling 79.81%; raw tiled
RF 90.87%/88.80%, small 87.50%. The existing raw RT-DETR pool's 91.70%/90.04%
ceilings and small 87.50% are higher or equal. RF therefore does not eliminate
the proposal ceiling problem despite its faster and better operational point
metrics. No placeholder category predictions were seen at this proposal floor.

Native RF global median 1.06 s, P95 1.38 s; uniform median 4.67 s, P95 6.24 s;
40 global-only and 136 total uniform model passes; peak RSS .645 GiB. CPU
with two threads, same local environment and captures as above. These results
are not whole-application performance. Neither architecture demonstrates the
90–99% accuracy objective or open vocabulary/occlusion/mask quality.

Replay the comparison without weights or photos:

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.replay_rf_detr docs/benchmarks/multiview-admission/rf-detr docs/benchmarks/multiview-admission
```

The observed tradeoffs recommend a new, separately frozen study of independent
class-agnostic instance proposals, retaining candidates before suppression,
and a learned crop classifier with real predicted-box negatives. Evaluate
geometry first, then class assignment, then rejection/duplicate suppression;
use a larger unseen, independently annotated collection with scene groups,
rare classes, tiny objects, explicit occlusion, masks and exhaustive labels.
Grounding DINO, SAM or another proposal source should qualify through genuine
incremental geometry before classification/verification, rather than adding
another correlated union. Do not select or refit the next candidate from the
40 held-out groups used here. Production integration demands separate
full-hybrid and system inference regression tests, CPU/CUDA/MPS measurements,
license review and secure local model provisioning. None is claimed complete.
