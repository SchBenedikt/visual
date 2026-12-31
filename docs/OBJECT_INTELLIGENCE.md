# Automatic object intelligence and precision evidence

## Architecture and evidence policy

Visual's normal pipeline remains accuracy-first. RT-DETR and Grounding DINO
supply localized boxes; SigLIP 2 proposes concepts and independently assesses
actual object crops. A native Florence-2 object-discovery pass proposes additional
literal concepts and approximate regions, then existing RT-DETR/DINO localization
or one additional DINO phrase pass independently grounds them. A Florence string
alone never becomes a localized object. Generation is bounded to 192 tokens,
12 literal concepts and 32 proposal boxes, with no external inference or tool
execution. It is not a full scene narrative or unrestricted semantic understanding.

The automatic supported evidence view shows same-category localization agreement
by distinct models (IoU >= 0.35 for Florence corroboration, >= 0.5 for detector
fusion, also retaining bounded crop-edge containment evidence) or independent SigLIP crop contrast. The latter compares normalized
cosine similarities against a broad candidate bank including alternative object
and background labels. An absolute margin >= 0.015 over the nearest different
literal concept supports the candidate; <= -0.08 is a strong contrary signal.
These are fixed heuristic decision rules, not calibrated likelihoods, and repeated
crops from a single detector do not count as independent models. Conflicting
independent crop evidence prevents automatic promotion. The strongest eight
non-person candidates and at most 24 further ambiguous/competing candidates
are assessed in batches of eight; the remaining raw candidates are unassessed,
not asserted false. Raw scores and original boxes remain accessible. Strong primary RT-DETR raw-score-only results (existing >= .75 convention,
without competing labels, crop-edge truncation or contradictory evidence) are
shown in a distinct always-visible table, not labeled independently supported.
Other raw candidates are accessible through the separate hypotheses section.
Manual correction is optional, not part of the automatic pipeline.

A supported view can lose true positives and retain false positives. Do not
interpret a margin or a SAM quality score as a probability, identity or proof.
Independent labeled validation, not a few selected examples, is required
before promising any operating point or probability calibration.

## Model provenance and local runtime

- SAM 2.1 Hiera Tiny: `facebook/sam2.1-hiera-tiny` revision
  `de431c4043854a71d8101e17995dfe596bf101a5` (Apache-2.0),
  155,908,064-byte safetensors checkpoint. Native Transformers `Sam2Model` /
  `Sam2Processor`; compatible image-architecture subset of the video checkpoint.
  [Model card](https://huggingface.co/facebook/sam2.1-hiera-tiny), [upstream](https://github.com/facebookresearch/sam2).
- Florence-2-base: `florence-community/Florence-2-base` revision
  `00921df66db728a9ceb750f5eca43e5c203a2051` (MIT),
  463,178,864-byte safetensors checkpoint. Native Transformers
  `Florence2ForConditionalGeneration`, no remote code or pickle.
  [Model card](https://huggingface.co/florence-community/Florence-2-base),
  [native model docs](https://huggingface.co/docs/transformers/model_doc/florence2).
- Both use explicitly downloaded pinned manifests, local-only loading,
  `trust_remote_code=False`, and safetensors-only weights. Native SAM preprocessing
  adds Torchvision 0.29.2; compatible with tested PyTorch 2.16.0. The direct
  pinned Torchvision package advisory query returned no known vulnerabilities.
  This is not a guarantee of absence of security issues.

## Object storage and visual tools

Schema 6 adds generation-scoped `object_regions` rows bound to the prediction
foreign key, real non-person SigLIP crop vectors, and optional selected SAM masks.
A retained preview must exist and match the actual first-frame prediction; a mask
is computed locally on that bounded JPEG and published only if its generation and
exact preview bytes still match. Up to 16 masks per media are stored using RLE
with explicit pixel/run bounds; no fabricated outline. A mask is a model output,
not verified segmentation ground truth. Full-resolution original segmentation,
video mask propagation, exhaustive automatic masks and mask AP are not measured
or implemented. Preview clearing deletes masks; delete/reset/reindex cascades
objects and vectors, and tenant-scoped compatible cache reuse copies vectors.

Object similarity is bounded-memory exact cosine retrieval over actual crop
vectors, up to 12 results, with the selected box in the corresponding retained
frame. It is not whole-image similarity or a biometric identity system. Person
boxes are not embedded as object regions; no face detection or recognition occurs.
Large-library region-query throughput is not yet measured. Geometric relations
(`left_of`, `above`, `inside_box`, `overlaps_box`) describe only normalized
image-plane boxes, not real-world proximity, actions, ownership or semantics.
At most 128 are returned; this is not a complete semantic scene graph.

## Measurements

The existing synthetic park image was used for local smoke tests only, not a
labeled segmentation benchmark. On native Apple Silicon CPU, pinned SAM
produced three candidate masks; post-processing to the actual 768×512 preview
returned the expected dimensions in 0.57 s including model loading. Native
Florence dense-region generation smoke completed in 5.10 s including load;
production uses bounded object discovery rather than dense captions. A first
integrated development run on the 960×640 retained park preview produced a
nonempty 5,858-pixel selected dog mask (159 RLE runs, raw predicted quality
0.9683) in 0.90 s including SAM model load; actual duplicate-region retrieval
returned cosine 1.0 from the identical image's stored crop. The prior integrated
run took 46.92 s including all model startup and concurrent benchmark activity;
this is not isolated camera latency.

![Actual SAM2 output on the synthetic park preview, dog masked in green](assets/screenshots/object-mask-actual.jpg)

The green pixels are the actual model mask, not a drawn outline or a measured
segmentation ground truth. The synthetic photo is unchanged outside the overlay.

The final production HTTP path, including actual region embedding persistence,
SAM mask retrieval, exact identical-region search and ephemeral camera snapshot,
passed all three real inference tests (102.89 s together during concurrent
validation). The final non-inference suite passed 89 tests with one optional skip, including
real native FAISS isolation, UI contracts and official evaluator adapter tests. See the
[official dataset report](OFFICIAL_BENCHMARKS.md) for frozen COCO results.

Continuous live camera remains an explicit snapshot workflow with one admitted
frame at a time; it does not persist live frames or regions and does not use a
lower-quality model. No real-time frame-rate or latency improvement is claimed.
The extra independent evidence stages add CPU cost. macOS FAISS/PyTorch runtime
coexistence is handled by process isolation; see [ANN_RUNTIME.md](ANN_RUNTIME.md).


### Fixed prior real-event development check

Two already-reviewed, real licensed photographs were rerun with the unchanged
final evidence policy. This is a development check, **not an independent
holdout or exhaustive annotation set**. The previously frozen selected boxes
and seven individually observed false boxes were reused exactly. The new
predictions and model-specific evidence are in
[precision-event-results.json](benchmarks/precision-event-results.json), with
source attribution, license and hash; original images are not redistributed.

| Real photo | Prior localized / selected | New raw localized / selected | Automatically supported localized / selected | Prior false boxes still supported |
|---|---:|---:|---:|---:|
| Market | 43 / 5 of 6 | 43 / 5 of 6 | 11 / 4 of 6 | 1 of 4 |
| DJ performance | 30 / 3 of 3 | 30 / 3 of 3 | 4 / 3 of 3 | 0 of 3 |

The supported view retained all selected sunglasses, headphones and wristwatch
locations in the DJ photograph. The earlier misleading car, bed and waterfall
boxes are still available as provisional evidence but are not promoted. At the
market, tractor, audio mixer and basketball-hoop alternatives were not promoted;
standing fan, motorbike, chair and bowl remain. A wrong boat label **still**
received positive crop evidence (margin +0.034, next alternative scooter) and
remains visible, so corroboration is not proof. Blue canopy remained in raw
results but lost supported presentation; green canopy still missed. Six of seven
previously observed false boxes are no longer in the automatic supported view,
while seven of nine fixed selected targets remain supported (eight in raw output).
These fractions are not general precision or recall: the target set was selected,
known, and non-exhaustive. No thresholds were fitted on the new outcomes.

Actual CPU wall times were 61.93 s (market, cold) and 33.30 s (DJ, warm) during
concurrent test/benchmark execution with two inference threads. Do not compare
these directly to isolated earlier four-thread timings. Reproduce with
`python -m scripts.evaluate_precision_events --images LOCAL_PUBLIC_INPUTS --models models --output result.json`.


### Independent frozen COCO validation subset

The eight seed-20270101 COCO val2017 image IDs were selected independently
before inference using original official annotations and an unchanged exact
class mapping. This is a tiny sample, not the full COCO benchmark. Official
COCOeval raw bounding-box AP (IoU .50:.95) remained **0.54973** before/after,
AP50 0.65893, AP75 0.61589, AP-small 0.66749, AR100 0.55459. At fixed score .50
and IoU .50, raw precision and recall were unchanged at 85.0% and 73.91%
(34 true positives, 6 false positives, 12 false negatives). Additional
out-of-COCO predictions are not judged false by COCO.

The independently supported-only subset yielded AP 0.42744, AP50 0.50,
AR100 0.42827. At the same fixed threshold, precision was 87.5% and recall
30.43% (14 TP, 2 FP, 32 FN). The 2.5-percentage-point increase in observed
precision came with substantial abstention and loss of true detections, so
this does **not** establish overall accuracy improvement or calibration. Raw
results remain available. Compared with prior pipeline: cold 31.62 s vs 25.93 s,
new warm median 23.32 s with concurrent validation and process peak RSS
4.248 GB. These timings do not establish isolated realtime performance.
The [baseline numerical record](benchmarks/official-coco-baseline.json) and
[final numerical record](benchmarks/official-coco-object-evidence.json) contain
exact same-image results and hashes. LVIS full validation AP, Open Images AP,
occlusion-stratified metrics, and independent segmentation AP were not measured.
