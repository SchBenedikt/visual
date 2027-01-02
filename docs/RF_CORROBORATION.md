# Independent RF-DETR corroboration of existing hidden detections

**Research only.** This is the distinct follow-up to the [actual integrated
multiview experiment](INTEGRATED_MULTIVIEW.md). That experiment observed 20
correct emitted baseline targets absent from the default held-out overlay,
but also 59 hidden unmatched predictions. Simply displaying all uncertain
boxes would create many false positives. Earlier [native RF-DETR](MULTIVIEW_ADMISSION.md)
had improved operating precision and recall at a selected point but failed
its AP gate as a standalone replacement. The hypothesis here is to use its
independent localization as *evidence for existing hidden primary boxes*;
not to add RF-only geometry or switch the primary detector.

## Fixed protocol and privacy guarantees

- Fresh independently frozen 32 training, 16 validation, 24 held-out COCO
  val2017 capture groups, seed `20270108`. All selected IDs, exact source-byte
  hashes and dHash distance ≤4 excluded across earlier experiments including
  the 40 groups of the integrated study. New selection SHA
  `ae8b4f5bc248656a40a79f12837d0cdc131bf40c4940b4d455bb44705ebd39fb`, annotation
  subset SHA `b8e62755849cf6d7cd4df746dd6da08568d49bb8b71c19942fd8ef9c4fa3c0ed`,
  and protocol SHA `029f17c5e0d9699f496e32dab16e5f2725bdd9e6285e90d455a5f22f5ac4b42e`
  were frozen before any native model inference. The prior 40 images do not
  inform fitting, validation selection or this test. COCO is public and the
  sample remains modest; exposure during foundation-model training is not
  ruled out.
- Actual production `Engine.analyze(path, '.jpg', Options())`, native RT-DETR
  and SigLIP downstream processing, one additional native RF-DETR global
  pass on identically decoded image bytes. All three weights from existing
  verified local cache; RF model and weight hashes match the pinned official
  [Apache-2.0 Large checkpoint](https://huggingface.co/Roboflow/rf-detr-large/tree/f62f7dd5252b61097cbace33886045816dadbde9),
  not restricted XL variants. See [upstream size-specific licenses](https://github.com/roboflow/rf-detr#license).
  No external API, no new model download, no user/private photos, no person
  identity, face embeddings or person crop embeddings. Person-class geometry
  and a missing-evidence flag are permitted; they cannot identify people.
- Train a regularized logistic rank head on actual **hidden primary
  proposals**, labeled matched or unmatched by official COCO emitted-row
  IoU .50 one-to-one class-aware matching, excluding crowd/ignored/capped
  detections. Features: native score, box area/aspect, crop-edge and conflict
  flags, best same-class and different-class independent RF IoU/native score,
  existing SigLIP crop margin where present, missing-evidence flag, generic
  person category indicator and global/crop source. No perfect GT crops,
  ground-truth inputs, identity, filenames or source IDs as features. Head
  rank is not a calibrated probability.
- Only existing hidden closed-category native proposals with exact
  same-category RF witness IoU ≥ .50 and native RF score ≥ .40 qualify for
  consideration. Never promote RF-only geometry or existing strong conflicts:
  internal edge fragment, competing label, strong crop semantic contradiction,
  or stronger competing-class RF response. Keep all existing visible results.
  Preserve native score, source, class, box, uncertainty and provenance.
  Add explicit independent RF witness model/revision/geometry/score and
  evidence metadata only. Crop/semantic embeddings and raw emitted result
  geometry are invariant; the private research policy is not used by normal
  API/service/worker inference.
- Compare predeclared direct RF raw-score cutoffs .40/.50/.60/.70/.80/.90 and
  supervised-admission ranks .40/.50/.60/.70/.80/.90. Independently compare
  native-primary-only threshold control .45/.50/.55/.60/.65/.70 with the same
  conflict exclusions. The native control is a diagnostic only, never a
  deployable candidate. Select each rule family independently on validation,
  and then strongest eligible direct/learned choice using gate status, F1,
  AP, preference for the simpler direct rule and higher cutoff. If all rules
  fail, freeze best unchanged as diagnostic. No test tuning.
- Gate on default-visible native scores: ≥2 additional matched true-positive
  instances, no lower precision, overall recall, small-object recall or
  official AP50:95. Preserve every prior visible row and all emitted
  scores/classes/boxes. Record both split gates, control outcomes, official
  matching counts by image/category, paired image-level bootstrap intervals,
  native-score/match agreement (not probability calibration) and actual
  wall-clock native pipeline/extra RF latency and shared-process RSS. AP is
  measured on emitted or visible rows only, not rejected proposals. Unknown
  open-vocabulary categories are counted separately, not mis-scored as COCO.
- Missing optional real Grounding DINO, OWLv2, Florence-2 and SAM weights and
  shared workspace storage limitation remain unchanged. Mandatory-only
  evaluation cannot demonstrate full-hybrid, open-vocabulary, occlusion,
  mask, high-resolution event generalization, CUDA/MPS, or universal 90–99%
  performance. No activation even if this mandatory-model point test passes.

## Reproduction

Use same pinned local COCO shard/annotation input and prior archived selections,
existing verified RT-DETR/SigLIP model cache, exact verified RF-DETR model
files from the preceding study, CPU two threads. The source selection is
prepared in a bounded streaming pass before model initialization, and native
paired records are atomically checkpointed per image.

```bash
python -m scripts.evaluate_rf_corroboration --val val.parquet \
  --annotations instances_val2017.json --captures work/rf-corroboration-captures --prepare-only
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2 \
python -m scripts.evaluate_rf_corroboration --val val.parquet \
  --annotations instances_val2017.json --captures work/rf-corroboration-captures \
  --models models --rf-model models/rf-detr-large --out work/rf-corroboration-trial --threads 2
```

## Completed real results

**Deployment gate failed. Do not select another threshold on the held-out
sample.** A compact verified head fitted on 100 actual eligible hidden
predictions across 32 training groups (39 matched and 61 unmatched). Selection
on validation froze learned rank .90, direct RF native-score cutoff .40 and
native-only raw control .45 **before test inference**. Frozen choice SHA
`a03fcd8788fb6ef9ba779555f79a353fbe5ade703e7d2bcfd6d7bf9b7e97457c`.
The selected learned rule passed validation, but did not promote any proposal
on the new test. Neither direct corroboration nor raw threshold control met
the precision gate, despite higher recall. The head therefore does not qualify
for production, even before full optional model validation.

| Actual default-visible evaluation | Precision | Recall | F1 | Small recall | AP50:95 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|
| Validation baseline (16 images/117 targets) | 87.93% | 43.59% | 58.29% | 20.00% | 47.61% | 51/7/66 |
| Validation frozen learned .90 | 88.33% | 45.30% | 59.89% | 24.44% | 47.79% | 53/7/64 |
| Validation direct RF .40 | 84.51% | 51.28% | 63.83% | 33.33% | 52.30% | 60/11/57 |
| Validation native raw .45 | 68.82% | 54.70% | 60.95% | 40.00% | 53.96% | 64/29/53 |
| Test baseline (24 images/157 targets) | 83.33% | 54.14% | 65.64% | 23.53% | 48.11% | 85/17/72 |
| Test frozen learned .90 | 83.33% | 54.14% | 65.64% | 23.53% | 48.11% | 85/17/72 |
| Test direct RF .40 (failed precision) | 80.15% | 66.88% | 72.92% | 43.14% | 56.72% | 105/26/52 |
| Test native raw .45 (failed precision) | 71.34% | 71.34% | 71.34% | 52.94% | 61.99% | 112/45/45 |

False discovery rate (FP/(TP+FP), not a classical false-positive rate with
unavailable true negatives): validation baseline 12.07%, learned 11.67%,
direct 15.49%, raw 31.18%. Test baseline and learned remain 16.67%, direct
19.85%, raw 28.66%. Direct corroboration added 29 visible boxes with 20 actual
new matched targets and 9 unmatched, a 68.97% incremental matched fraction;
raw-only control added 55 net visible detections with 27 more true and 28 more
false positives (49.09% incremental matched fraction). A new source of
geometric evidence is more selective than lowering the native score cutoff,
but 68.97% is below baseline visible precision and thus insufficient to pass.
The high learned cutoff .90 instead accepted nothing on the held-out set.
This is a genuine negative result, not a basis for a more favorable cutoff
chosen on test. Paired held-out learned deltas/intervals are all exactly zero.
Validation paired learned F1 delta +1.60 percentage points [0.00,+4.31].

### Genuine small-target recovery

Official matching by existing emitted ground-truth IDs, not just extra
rectangle count, shows two newly visible small matched person boxes in
validation with the learned head and no unmatched promotions; no identity
information or person crop embeddings were collected. On test the learned
rule promoted none. The unchanged direct diagnostic recovered 20 actual
new matched GT IDs, with no previously visible matched target lost: ten small,
eight medium, two large. Categories include seven people, four cars, tables,
phone, boat, sheep, umbrella, traffic light and other existing localizations.
It also promoted nine unmatched boxes. Native geometry and scores are unchanged.

| Held-out official small-target subset (51 targets) | TP | FP | FN |
|---|---:|---:|---:|
| Baseline and learned | 12 | 2 | 39 |
| Direct RF .40 diagnostic | 22 | 8 | 29 |
| Native raw .45 diagnostic | 27 | 12 | 24 |

The full emitted output is invariant: held-out 114TP/56FP/43FN, precision
67.06%, recall 72.61%, F1 69.72%. The method can only reveal already detected
objects; it cannot solve missing proposals, incorrect classes, or universal
recognition. Validation emitted 67/34/50. Default-visible AP50 improves from
57.97→70.06 for direct RF, 76.49 raw, neither qualifying. Learned native-score
match ECE/Brier unchanged on held-out .0669/.0989; validation .0847/.1030→
.0922/.1029. No evidence of calibrated probabilities. No placeholder RF
categories were emitted at the native proposal floor.

CPU, two threads, real mandatory `Engine.analyze` plus RF forward: held-out
baseline median 7.94 s and P95 11.00 s; RF extra median 1.13 s and P95 1.41 s;
combined median 8.99 s and P95 12.25 s; total 172.39 + 27.40 = 199.80 s. Shared
process peak RSS 2.01 GiB. Three native weights loaded from existing verified
local cache, 12 MB selected source image bytes, no new model downloads. These
measurements include actual image decoding for the RF forward; the lightweight
postprocessing selection cost is not separately timed. GPU/MPS and full optional
hybrid memory/latency remain unmeasured.

### Next larger training and integration strategy

Stop tuning successive tiny evaluation sets. The next scientifically useful
step is a substantially larger, independently annotated collection: hundreds
to thousands of distinct capture groups, with at least thousands of *actual
hidden detector proposals* including meaningful hard negatives across size,
class, view, occlusion and source. Reserve disjoint capture-group development,
validation, and sequestered test sets, including difficult real events, indoor
and outdoor scenes, technical objects, clothing/accessories and rare labels
with explicit negatives. Native RF and other independent model agreement can
supply candidate features; fitting must learn from actual predicted-box
matched/unmatched examples. Preserve raw score and provenance, fit calibrated
visibility admission using validation-only operating selection, and compare
same-pool raw controls, direct evidence, learned verifier and baseline. Build
an independent full-hybrid model custody and quality test (the four missing
optional pins need 1,936,280,463 bytes before caches and working resources).
Measure true class-aware localization/segmentation/rare/occluded quality and
end-to-end visible versus emitted results, with confidence calibration and
hardware regressions. Reserve sufficient storage and memory, measure actual
model residency and avoid unbounded accelerator allocations. No weights or
new user/private photos should be transferred without explicit authority.

A minimal safe integration to test **after** larger independent quality gates
pass is a trusted internal evidence-only hook after actual source
specialization and crop evidence; restrict exact primary detector and RF
checkpoint identities, native same-class witness geometry and one bounded
forward. Keep the existing primary and open-vocabulary branches unchanged,
all prior visible results, model provenance and native score; refuse
contradicted/competing/edge-fragment evidence. Use no face/identity embedding.
Freeze internal admission policy and model manifest in resolved pipeline
fingerprints for media jobs/caching, do not introduce a user-selectable quality
mode or modify default behavior until full optional validation is complete.
No deployment change is justified by the present small experiment.

### Replay and actual visual evidence

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.replay_rf_corroboration docs/benchmarks/rf-corroboration
python -m scripts.analyze_rf_promotions docs/benchmarks/rf-corroboration --output /tmp/promotions.json
```

The archive contains source-group hashes, exact actual native output rows,
model manifests, learned head, frozen validation choices, full official
matching metrics, score/match diagnostics and per-promotion witness/target
attribution. Source photo bytes and UI screenshots are not committed. Visual
panels identify the frozen learned candidate and separately labeled failed
precision-gate direct diagnostic; they are illustrative, not additional tests.
Verified CC BY 2.0 source credits include Elliott Brown, *Edgbaston Reservoir -
boats - Midland Sailing Club* ([original](https://www.flickr.com/photos/ell-r-brown/5688458390/));
Greta Ceresini, *Harley Life* ([original](https://www.flickr.com/photos/greceres/6988704388/));
and Benjamin Sandford, NOAA/NMFS/NWFSC/FED/PF (NOAA Photo Library), *ship1244*
([original](https://www.flickr.com/photos/noaaphotolib/9687057660/)). Photo
adaptations add actual detection overlays under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
Where attribution is unavailable, the source pixels are omitted and only exact
coordinate diagrams are used.
