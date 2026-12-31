# Source-specialized visual recognition

## Why a source-specialized architecture

Three earlier isolated candidate experiments demonstrated a real trade-off:
D-FINE improved raw closed-category AP/recall but substantially worsened fixed
raw precision; unconditional OWLv2 improved previously observed open-event
false boxes but worsened emitted COCO precision. Model-specific threshold and
offline novel closed-category supplementation did not satisfy the combined
precision/recall acceptance gate. None was promoted. The source-specialized
architecture targets the actual source of that error instead of hiding boxes
in a stricter UI overlay or inflating scores.

- Preserve the original RT-DETR + Grounding DINO + independently grounded
  Florence localized output for the exact official 80 COCO category IDs and
  explicit custom-label requests. No D-FINE replacement, score averaging,
  or novel closed-category admissions (development trial rejected those).
- Reuse the primary global and adaptive tile rows, SigLIP concept retrieval,
  Florence generation and semantic feature stage. Native OWLv2 evaluates a
  competing joint vocabulary of the existing closed and curated classes and
  at most eight image-conditioned concepts (hard cap 180 queries, at most
  four actual passes: global, two coverage tiles, focused accessories).
  Its alternative branch also independently localizes Florence-generated
  proposals with the existing DINO model where required.
- Emit the alternative branch's actual broad non-COCO localized results, not
  duplicate closed detections. Preserve the baseline closed geometry, raw
  score, model, revision and evidence without cross-source NMS after selection.
  Alternate-source raw proposals remain visible in explicit diagnostics,
  including their original model scores and boxes; they are not falsely
  described as absent objects or indexed as normal detections.
- Preserve the baseline crop evidence budget and independently assess the
  alternative branch's bounded real crop embeddings (32 per branch, maximum
  64 selected vectors per sampled frame), remapping to final sequence IDs.
  Existing generation fences, tenant isolation, masks, region search, delete,
  reset, reindex and no-retained-original behavior are unchanged.

## Model provenance and deployment

Pinned [Google OWLv2 Base ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble),
revision `cfd3195ba4ea9592eec887ded089f4c08eff231d`, Apache-2.0, actual
619,918,824-byte safetensors weights. Native Transformers
[OWLv2 model/processor](https://huggingface.co/docs/transformers/model_doc/owlv2),
locally verified manifest, `trust_remote_code=False`, local files only, no pickle.
Class raw threshold .15 and independent objectness raw threshold .20 are the
fixed development-tested OWLv2 proposal rules, not calibrated probabilities.
Actual postprocessor label/score patch order is checked before attaching
objectness evidence. No external inference, extra paid provider, per-image
ground-truth prompt, or face/identity recognition.

`visual ensure-models` includes the pinned OWLv2 checkpoint. Existing model
sets without it retain their explicitly reported old baseline; legacy jobs
queued before upgrade retain their original source behavior. The automatic
resolved source policy is frozen before pipeline hashing and job persistence;
manifest verification fails closed. Explicit older alternate detector and
extended-threshold/budget configurations preserve their previous behavior,
not exposed as normal speed/quality profiles. No schema migration.

## Evaluation protocol

See `benchmarks/source-specialization-gate.md` for the frozen acceptance rule;
closed raw AP/precision/recall nonregression, actual broad selected targets and
blinded raw error review on two fresh licensed real-event photographs, and
operational resource bounds. The development source-specialization selection
is based only on previously reviewed market/DJ and disjoint COCO DEV12.
The new independent COCO20 seed20270105 previously untouched and fresh real
photographs with selected annotations frozen before inference form validation.
`python -m scripts.evaluate_specialized_pair` captures actual baseline localized
rows before selection from the same real shared inference, verifies exact
closed raw invariant and frozen input/model hashes, and measures additional
source stages without claiming isolated baseline latency. No threshold tuning
on the independent holdout; no universal accuracy or realtime claim.


### Actual development result (before independent validation)

The actual integrated DEV12 candidate was run with the pinned local default
models and same frozen official COCO image byte hashes/annotations/mapping as
the archived baseline. Every image's closed localized category, raw score,
normalized geometry, model and revision were identical (89 mapped predictions).
Official AP .727074, AP50 .851670, AR100 .743112; fixed .50 precision .803279,
recall .753846 (49 TP/12 FP/16 FN), all-emitted precision .693333 and recall
.800000 (52 TP/23 FP/13 FN) were exactly unchanged. Non-COCO unscored localized
candidates 158→53, which is not a precision statistic. Observed warm CPU median
23.77 s vs baseline 25.44 s (prior baseline ran concurrently, not a controlled
speed comparison), RSS 4.833 GB vs 4.413 GB.

The final evaluation-only paired method reproduced all 19 archived actual
localized baseline rows on a development image, exact category/score/geometry/
model/revision; candidate closed output exact. The two already-reviewed public
real DEV images, fixed selected boxes and old tracked false boxes, were rerun
with the actual shared-stage method:

| DEV photo | Raw selected baseline → specialized | Prior tracked false boxes baseline → specialized |
|---|---:|---:|
| Market | 5/6 → 5/6 | 4 → 1 |
| DJ performance | 3/3 → 3/3 | 3 → 2 |

Overall 8/9 selected true targets unchanged, 7→3 previously known raw false-box
matches. This is actual detection source selection, not an overlay suppression;
raw alternate proposals remain accessible. The earlier unconditional novel
closed variant added six rows without additional true positives on DEV12 and
reduced all-emitted precision to .650000, so it remains disabled. No D-FINE
geometry substitution is enabled. Market/DJ are already reviewed development
examples, not independent exhaustive precision. Actual paired wall times on
these larger photos were 114.52 s and 30.16 s; CPU costs are image-dependent.
The frozen new holdouts are the independent validation, not these DEV numbers.


### New independent real-event quality gate: passed

Two genuinely new public CC BY-SA 4.0 original photo files and 12 selected
object boxes were independently frozen before inference (annotation SHA-256
`53c0603a686ffa0d07ec67a6954ee943d262b2f3309c51675a5198ff6ba19cc7`).
The raw source masks and exact input/source author/license are in the numerical
benchmark records; original photographs are not redistributed. All predictions
were produced by the actual frozen engine (SHA-256
`3ae52da20e1f9b1bb70486a22777d02979bd65a456d0d24611003707143ab447`),
not synthetic boxes or UI hiding. The same actual input and shared baseline
branch produced both localized result sets; closed raw output was invariant.

| Independent selected targets | Baseline raw | Specialized raw |
|---|---:|---:|
| DJ crowd (7 targets) | 4/7 | 4/7 |
| Street art (5 targets) | 4/5 | 5/5 |
| Broad objects | 6/10 | 7/10 |
| Closed controls | 2/2 | 2/2 |
| Total selected | 8/12 | 9/12 |
| Raw localized candidates, all classes | 78 | 74 |

New actual broad matches include the speaker cabinet (IoU .878), and black
framed eyeglasses (.745). A previously matched red cable coil is now missed
(baseline IoU .606), so gains are not universal. The mural remains localized
(baseline IoU .977, specialized graffiti .804); red sunglasses improve
.739→.779, while headphones .955→.632, earring .810→.628 and bracelet
.690→.631 have poorer matching geometry but remain above .5. The bottle/cup
closed controls retain the exact same actual geometry and raw model scores.
Mixing console and camera are still missed. Selected boxes are finite,
non-exhaustive annotations, not overall precision or AP.

An independent single-reviewer source-blinded random raw-detection sample
(seed 20270106, 12 per model per image, 48 total) was judged before unblinding
by the fixed correct/incorrect/indeterminate rubric. Frozen judgments SHA-256
`805fa5d07b678ca80458f183ecaac5b32773d63e4b703bad2dfb7c00b36125d1`.

| Raw sampled labels | Baseline | Specialized |
|---|---:|---:|
| Correct | 10/24 (41.7%) | 12/24 (50.0%) |
| Clearly incorrect | 13/24 (54.2%) | 9/24 (37.5%) |
| Indeterminate | 1/24 | 3/24 |
| Determinate diagnostic precision | 43.5% | 57.1% |
| Correct-fraction ambiguity bounds | 41.7–45.8% | 50.0–62.5% |

Four fewer clearly wrong detections and two additional correct detections
meet the predeclared meaningful improvement criterion, with two more
indeterminate labels. This is a tiny single-reviewer diagnostic, not statistical
proof of generalized precision, a calibrated confidence or an end-user manual
review requirement. Residual errors include stage light/flight case as speaker,
mural shapes as bear/elephant, skirt as dress, case as TV and printed shirt as
backpack. All raw alternate-source proposals remain inspectable as diagnostics.

**Important CPU latency cost.** The actual paired original-resolution 8000×5333
DJ photo took 242.94 s (measured alternate-source stages 207.46 s), the
5184×3456 street-art photo 71.52 s (extra stages 42.02 s); actual process peak
RSS 5.821 GB, two CPU threads, no recorded thermal warnings during the run.
Subtracting measured extra stages does not constitute a controlled baseline
latency experiment. Large photographs can be substantially slower; no real-time
or general throughput claim. The ordinary COCO held-out operational gate is
measured separately.

### New independent official COCO validation: passed

The untouched 20-image COCO 2017 validation sample (seed `20270105`, previous
40 images excluded) contains 139 non-crowd ground-truth objects. Selection
SHA-256 `d3eac33dd037b6e31c4cf8686f2231ffca56d68e26f0fc429ba422365b2f9d18`;
annotation SHA-256 `7017ad78f51506b8289b0ee0a44227668882629661496a36b7de64839f3faea6`.
The frozen engine executed paired actual shared-input inference, asserted the
closed localized signature on every image and verified unchanged model
manifests and engine fingerprint. All 159 mapped raw predictions and metrics
were unchanged, including raw score, localization and source. No detection
threshold was fitted on this validation sample. Full numerical records and
actual output/error examples are in
[`source-specialization-independent-coco-pair.json`](benchmarks/source-specialization-independent-coco-pair.json)
(SHA-256 `997114f1b428e25bc72703eab9dd6474fa7c90bc8365bab83f1f6a1b154922b9`).

| Official COCO bbox metric | Baseline | Specialized |
|---|---:|---:|
| AP (.50:.95) | 59.01% | 59.01% |
| AP50 | 69.09% | 69.09% |
| AP75 | 62.57% | 62.57% |
| AP small | 42.20% | 42.20% |
| AP medium | 58.48% | 58.48% |
| AP large | 75.46% | 75.46% |
| AR100 | 64.00% | 64.00% |
| Precision, raw score ≥ .50, IoU ≥ .50 | 70.07% | 70.07% |
| Recall, raw score ≥ .50, IoU ≥ .50 | 69.06% | 69.06% |
| TP / FP / FN, raw score ≥ .50 | 96 / 41 / 43 | 96 / 41 / 43 |
| Precision, all emitted | 62.89% | 62.89% |
| Recall, all emitted | 71.94% | 71.94% |
| TP / FP / FN, all emitted | 100 / 59 / 39 | 100 / 59 / 39 |
| Outside-taxonomy predictions (unscored) | 361 | 113 |

COCO categories remain exactly invariant, rather than improved. Outside-taxonomy
candidates are not scored by COCO and are not assumed false. Real-event
independent diagnostics above provide separate evidence of improved broad
recognition and fewer wrong sampled raw labels. The operational gate also
passed: actual 20-image paired elapsed 507.62 s; warm median 24.94 s; measured
extra-source stage warm median 2.82 s; peak process RSS 5,497,864,192 bytes
(5.120 GiB), two CPU threads. These times are shared-stage pair measurements,
not isolated baseline throughput. Occlusion severity, full COCO/LVIS/Open Images
AP, mask AP, GPU latency and population-wide precision are not measured.

Validation of the frozen implementation on macOS: 101 non-inference tests
passed, one skipped, three inference tests separately passed (76.72 s), and
Ruff plus whitespace checks passed. The real inference tests exercised native
pinned model loading, HTTP, active source specialization, SAM2 segmentation,
region search and ephemeral camera capture. Docker was not available locally;
container build and smoke tests remain required CI checks.
