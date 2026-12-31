# Recognition quality protocol

This protocol separates real measured performance from development goals. **The
96% target has not been reached.** No confidence score, benchmark fixture, small
hand-picked sample, or display-policy change is a substitute for class-aware
object detection quality on a frozen representative test set.

## 1. Freeze a target and operating point before test inference

The project aims for the following on an exhaustively annotated evaluation
scope, measured as separate metrics, not a single ambiguous accuracy number:

| Metric | Development target |
|---|---:|
| Class-aware micro precision, IoU ≥ 0.50 | ≥ 0.96 |
| Class-aware micro recall, IoU ≥ 0.50 | ≥ 0.96 |
| F1 at that exact operating point | ≥ 0.96 |
| Small-object recall | ≥ 0.90 |
| Explicitly annotated occluded-object recall | ≥ 0.90 |
| False discovery rate | ≤ 0.04 |
| Duplicate rate | ≤ 0.01 |

Report AP50, AP50:95, AR, AP by object size, mask AP, per-category performance
(including rare categories), calibrated ECE where justified, resource use,
per-image false positives and coverage/abstention separately. A value of zero is
a measured result; JSON `null` means unmeasured/undefined. Never substitute
zero for missing measurements. The evaluator's `goal_assessment` reports
which goals are met **only on that declared scope and split**. No finite sample
establishes a universal guarantee.

Before the candidate touches test labels or images, freeze the selected
checkpoint manifests, source revisions, inference/options hash, category
mapping, operating-point score threshold, evidence-status inclusion rule,
matching rule, input file hashes and annotations. Record the same details for
the baseline. Select the operating point on a development/validation set,
never on test results. A separate calibration split is required for advertised
probabilities. Maintain unfiltered raw rows for audit.

## 2. Data collection and independence

The following is a **proposed minimum sampling plan, not an already collected
or measured benchmark**. Build a catalog of appropriately licensed real public
images, selected and annotated independently of the models. Use ten primary
strata, assigning each capture group to exactly one stratum before inference
and recording secondary tags as metadata:

1. Group events and crowded scenes.
2. Indoor rooms, household items and furnishings.
3. Streets, architecture, infrastructure and vehicles.
4. Nature, vegetation, animals and outdoor scenes.
5. Electronics, server rooms, tools and technical equipment.
6. Clothing, accessories, small objects and object parts.
7. Food, bottles, packaging and everyday objects.
8. Art, graffiti, paintings, materials, logos and signage.
9. High-resolution wide scenes with unusually small background instances.
10. Poor lighting, blur, heavy overlap and partial occlusion.

A starting plan is 30 development, 15 calibration, 15 validation and 60 final
test **independent capture groups** per stratum (600 test groups, not merely
600 near-identical frames). Use more groups if rare categories or the small/
occluded strata are underrepresented. The proposed plan is not a statistical
power guarantee. Publish actual sample sizes, per-class support, size and
occlusion support, subgroup results, and finite-sample group-bootstrap
intervals. A separately named training collection is needed for supervised
fine-tuning; it must not overlap any evaluation group.

### Grouped split selection

Make a pre-reviewed licensed catalog JSON array with each entry containing
`image_id`, `group_id`, `stratum`, `sha256`, `file`, `source`, `author`,
`license`, `width` and `height`. Record the original source and full
attribution/licensing information in the annotation manifest too. Give related
frames, crops, reposts, transformations, and near duplicates the same group
ID. Derive a stable identifier from the underlying capture/source (not a
temporary filename), check exact hashes and perform near-duplicate review
across datasets. COCO and LVIS can use the same source images; different
dataset names do not prove independence. Foundation-model training exposure
is unknown unless the model publisher provides auditable evidence.

A plan file maps each stratum to counts of groups by split. For example, an
illustrative one-stratum fragment:

```json
{"street": {"development": 30, "calibration": 15, "validation": 15, "test": 60}}
```

Use the deterministic selector before manual labels or detector outputs are
examined:

```bash
python -m scripts.freeze_quality_selection \
  --catalog catalog.json --plan plan.json --seed 20270106 \
  --history previous-evaluation-images.json --output frozen-selection.json
```

It samples sorted groups using a fixed seed, preserves groups within one
split, refuses insufficient allocation, excludes whole prior groups and exact
previous image bytes, and records the catalog, plan and history hashes. The
history file uses an `images` list with `sha256` and `group_id` for every
previously viewed/development/test image. Keep expanding that history. A test
once examined becomes historical evaluation data; it cannot be used as fresh
test data for the next tuned candidate.

### Annotation contract

* Annotators must work from original pixels and a written, frozen ontology,
  without model boxes/scores/classes visible. Prefer two independent reviewers
  and recorded disagreements/adjudication on difficult categories. Manual
  benchmark annotation does **not** imply manual review of normal media.
* Annotate every reasonably distinguishable instance of each claimed class in
  the declared scope, with tight, visible-box geometry (not guessed extent).
  Clearly separate a whole object from its legitimate, separately recognizable
  parts; predeclare how the ontology counts each. Use a unique target ID.
* Record partial/heavy occlusion according to visible evidence (e.g. partial
  means some visible portion blocked; heavy means more than half of expected
  object extent visibly blocked, or only a small identifiable part remains).
  Record unknown instead of guessing when extent is not inferable.
* Record ignore regions for genuinely ambiguous, non-separable or not scored
  instances. In custom diagnostics a same-category ignored box absorbs a
  qualifying-IoU prediction after ordinary targets have been considered.
  Official crowd/group-of policies are different; use their evaluators.
* Annotate pixel masks on the same full-image raster when a mask evaluation is
  planned. Do not convert a rectangle into a semantic mask or treat a crop-
  relative mask as a full-image mask without explicit coordinate provenance.
* Explicitly freeze an alias→canonical table before inference. Synonyms may be
  equivalent by that table; a broader parent class is not automatically
  interchangeable with a narrow subtype. Keep ontology versions and all
  aliases; do not introduce a label to rescue a failed test prediction.
* Distinguish `exhaustive` (all eligible instances within declared ontology)
  from `selected` (named target boxes only). Selected targets establish only
  selected-target recall. An unmatched detection may be a valid unannotated
  object and cannot be considered a false positive, duplicate, or negative
  calibration example.
* Preserve original image hashes and source, author, license, dimensions,
  time/source provenance; do not redistribute image bytes unless license and
  authority are verified. No identity data is required.

## 3. Offline canonical evaluator

`scripts/evaluate_quality.py` accepts a completed prediction dump and a frozen
annotation manifest using normalized `[x1,y1,x2,y2]` boxes in `[0,1]`. It
does not run, fetch or adapt a model.

Minimal **synthetic schema example** (not actual benchmark data):

```json
{
  "schema": "visual-quality-v1",
  "dataset": "example fixture only",
  "scope": "exhaustive",
  "annotation_protocol": "Explicit, exhaustive eligible target classes",
  "taxonomy_version": "v1",
  "taxonomy": {"object.cat": "object.cat", "cat": "object.cat"},
  "unmapped_policy": "unscored",
  "operating_point": {
    "score_threshold": 0.5, "statuses": null, "score_type": "raw_rank_score"
  },
  "bootstrap_seed": 20270106,
  "images": [{
    "image_id": "example", "group_id": "capture-example",
    "sha256": "<64 lowercase hexadecimal characters from actual original image>",
    "split": "test", "file": "example.jpg",
    "source": "<public source URL>", "author": "<credited creator>",
    "license": "<actual license reference>", "width": 100, "height": 100,
    "annotations": [{
      "id": "1", "category": "object.cat",
      "box": [0.1, 0.2, 0.4, 0.5], "occlusion": "partial"
    }]
  }]
}
```

Canonical IDs must have identity entries in the taxonomy; aliases must map
directly to a canonical ID. `unmapped_policy: "unscored"` is appropriate for
a restricted ontology. Only an independently confirmed exhaustive open
annotation policy may use `"false_positive"` for unmapped labels. Outside
taxonomy labels are reported either way. For a selected scope this policy
must be `unscored`.

Each completed prediction dump has:

* `schema: "visual-quality-v1"`, `complete: true`, `run_id`,
  `manifest_sha256` (exact manifest bytes), `split`, `engine_sha256` and
  `pipeline_sha256` (immutable code and inference-options digests),
  `model_manifests` mapping each actual model to its manifest SHA-256, and
  optional hardware provenance (processor/backend, memory, software versions,
  precision and thread count; no personal identifiers).
* `records` array with exactly one record per image in the selected split.
  Each must have `image_id`, `image_sha256`, `predictions` array. The list
  contains only actual emitted, localized object detections; omit scene
  tags, unlocalized concepts, and source-diagnostic-only alternatives.
* Prediction: a `category` alias/ID, normalized `box`, raw `score` in
  `[0,1]`, optional `status` (e.g. `supported` or `candidate`). Do not
  add a calibrated probability unless legitimately obtained.
* Optional actual per-image `seconds`, `rss_bytes`, `vram_bytes`. Clarify
  in run provenance whether RSS is peak/cumulative or sampled, cold/warm
  model loads and whether GPU memory is allocated, reserved or device total.
  Missing resource measurements stay null, not zero.
* Optional common `mask_size: [width,height]` per annotated image with true
  full-image masks as row-major alternating background/foreground RLE
  (`mask: {"width":..., "height":..., "counts":[...]}`). Both target and
  prediction must use that exact raster. Bounded mask storage permits up to
  1,048,576 pixels and 100,000 runs. Custom mask AP is null unless masks exist
  for every target in the exhaustive scope; missing emitted masks cannot be
  replaced by boxes.
* Optional calibration declaration `calibration: {method,
  artifact_sha256, fit_manifest_sha256, fit_split:"calibration",
  fit_image_sha256:[...]}`: list must exactly match a disjoint declared
  calibration split in this manifest. Each evaluated emitted object needs a
  distinct calibrated `probability` field. ECE (10 equal-width bins) and
  Brier score are detection-level diagnostics for emitted objects; raw
  detector or semantic scores and omitted objects are not probabilities.
  The evaluator verifies provenance metadata, not calibration artifact
  training itself.

```bash
python -m scripts.evaluate_quality \
  --manifest frozen-manifest.json --predictions candidate.json --split test \
  --history previous-evaluation-images.json --images /local/public-inputs \
  --output candidate-quality.json
```

The optional `--images` verifies original local file SHA-256 hashes and
rejects paths outside the source directory. Without it, record hashes are
cross-checked against the manifest but original file bytes are not verified.
An incomplete run, missing/duplicate IDs, altered hashes, overlapping image
groups across splits, invalid geometry, scores or mask dimensions fails
rather than silently omitting data.

### Metric definitions

* Fixed results: deterministic descending raw rank score, tie by input index,
  best qualifying IoU to an unused same-category target. TP is a matched
  detection. FP is an unmatched evaluated detection, including wrong class,
  localization error, or duplicate; FN is an unmatched eligible target.
  Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN),
  FDR = FP/(TP+FP). Duplicate = additional matching-class/IoU detection of an
  already matched instance; duplicate rate = duplicates/(TP+FP). FP/image
  includes empty negative images. Duplicates are not removed retroactively.
* Compare `fixed` (frozen threshold/status policy) with
  `all_emitted_diagnostic` (no status/score filtering). Report excluded
  candidates and per-status outcomes; artificially suppressing outputs cannot
  count as improved completeness.
* Custom AP is macro per class with annotated targets, using 101-point
  interpolated precision at thresholds 0.50 through 0.95. AR for max 1, 10,
  100 is averaged over those IoUs with the stated per-image cap. Fixed score
  cutoff is not applied to AP/AR; the declared evidence-status policy is.
  Size AP ignores targets outside the selected original box-pixel-area
  stratum and unmatched predictions whose box area is outside it. Box area
  < 32² is small, 32² ≤ area < 96² is medium; larger is large. Occlusion
  recall uses only explicitly labeled targets, with unknown as its own group.
  These custom metrics are **not official COCO/LVIS/Open Images AP or AR**.
* Report per-category fixed P/R/F1, per-size and per-occlusion target recall,
  bounded error examples, and finite-sample descriptive 95% percentile
  intervals via 1,000 deterministic image-group bootstrap replicates.
  Correlation within a capture group is preserved; intervals don't imply
  coverage of deployment distributions. Empty denominators are null.
* Mask AP uses actual RLE pixel IoU, not box IoU. Missing masks from an emitted
  detection count against its mask performance if exhaustive target masks
  exist. If target masks are absent, it is unmeasured.
* Semantic relations, OCR text/error rates, image descriptions, material and
  attribute correctness need separate task-specific exhaustive annotations
  and scoring. Do not include scene tags and object parts in unrelated box
  scores. These metrics have not been established by the current archive.

## 4. Official public dataset adapters

Use [COCO's official detection protocol](https://cocodataset.org/dataset/detection-eval.htm)
for official 80-class bounding-box/mask AP; unrelated predictions are not
scored there and COCO does not provide an exhaustive per-instance occlusion
severity indicator. Use the [official LVIS API](https://github.com/lvis-dataset/lvis-api)
for federated long-tail annotation semantics and AP/AR. LVIS unverified
classes are not implicit negatives. The [Open Images evaluation protocol](https://storage.googleapis.com/openimages/web/evaluation.html)
requires its verified positive/negative labels, hierarchy, and group-of
semantics; the existing exporter writes challenge CSV and explicitly reports
that official metrics remain unmeasured until evaluated separately.

In an isolated evaluation environment:

```bash
python -m pip install -e '.[dev]'
python -m pip install 'pycocotools==2.0.11' setuptools wheel
# Official NumPy-2-compatible upstream LVIS revision (legacy setup imports pip):
python -m pip install --no-build-isolation \
 'lvis @ git+https://github.com/lvis-dataset/lvis-api.git@7d7f07def11da91f8b2710ce352c62a78fd5a7ad'
```

The PyPI release LVIS 0.5.3 still uses removed `np.float` on NumPy 2; the
pinned upstream commit uses the builtin `float`. A clear error is raised for
that legacy incompatibility; there is no global NumPy monkeypatch. The pinned
official implementation passed the federated annotation regression fixture
on NumPy 2.6.0 and Python 3.12. See [OFFICIAL_BENCHMARKS.md](OFFICIAL_BENCHMARKS.md)
for raw official dataset commands. `--iou-type segm` on the existing official
adapter requires a frozen COCO/LVIS prediction file containing real Visual
row-major RLE masks with `source: "original_image"`, exactly matching the
original image dimensions; it converts them to COCO RLE. Preview masks are
rejected rather than silently upscaled, and missing masks are counted. Because
the archived pipeline emitted boxes, not exhaustive original-raster masks,
real official mask AP remains unmeasured. Synthetic adapter unit tests are
capability checks, not model accuracy.

## 5. Actual reproducible archive baseline

The prior PR17 20-image COCO subset (139 labeled objects; 80-class mapping)
and two real selected-event images are observed historical evidence. Replaying
the exact annotation hash and actual prediction rows with pycocotools 2.0.11
reproduced **all** archived official metrics and fixed/all-emitted counts.
All 159 mapped raw predictions stayed identical after source specialization.
No inference was repeated in this replay.

```bash
python -m scripts.replay_quality_archive \
  --coco-annotations docs/benchmarks/source-specialization-independent-coco-annotations.json \
  --output docs/benchmarks/quality-archive-summary.json
```

The [machine-readable replay](benchmarks/quality-archive-summary.json)
records all input SHA-256 digests, the exact official AP/AR and the
supplementary custom duplicate/error audit. The annotation subset is preserved
from the actual archive; see [its license and provenance](benchmarks/source-specialization-independent-coco-annotations.LICENSE.md).
No source photographs or weights are included. Without the annotation flag
the audit verifies the raw mapped signatures and archived count consistency,
but does not claim to rerun the official evaluator.

| Historical scoped COCO metric | Value |
|---|---:|
| Fixed-score precision (≥ .50, IoU ≥ .50) | 70.07% (96 TP / 41 FP) |
| Fixed-score recall | 69.06% (96 TP / 43 FN) |
| Fixed-score F1 | 69.57% |
| Fixed-score FDR | 29.93% |
| Fixed-score small-object recall | 50.00% (27/54) |
| AP50 | 69.09% |
| AP50:95 | 59.01% |
| AP small | 42.20% |
| All-emitted precision / recall | 62.89% / 71.94% |
| Custom mapped duplicate rate (not official COCO) | 0.73% (1/137) |
| Custom FP/image at fixed operating point | 2.05 |
| Real-event selected target coverage | 8/12 → 9/12 |

The two real-event results were independently re-matched from the saved model
outputs against their pre-frozen selected boxes. They do not establish overall
precision, F1, AP, or duplicate rate. The archived mapped COCO result ignores
unmapped broad concepts; its F1 cannot be treated as universal recognition.
Real mask AP, calibrated ECE and occlusion recall are unmeasured. Actual
performance observations are shared-stage historical CPU timings, not a new
isolated throughput test or evidence of GPU use. Record resource metrics for
each new end-to-end trial.

## 6. Iteration and final acceptance

First measure this current baseline on disjoint development and validation
data. Then compare alternative components, including a removal/ablation
control per new model, data/ontology changes flagged separately, and the same
source bytes, inference budget, output policy and annotation scope. Diagnose
false labels, duplicate rows, missed small/occluded targets, poor geometry,
foreground/background errors, uncertainty and category-specific failures;
retain actual annotated comparisons including failed cases. Freeze the best
candidate before final test inference, and do not inspect the test set while
tuning it. Re-run a fresh representative holdout for future redesigns.

These tools make the target measurable; they do not themselves improve the
detector. No model reaches the stated target merely because a synthetic
fixture passed or a selected photo looks convincing.
