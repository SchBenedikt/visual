# Fundamental high-accuracy recognition review

**Status: measurable progress, 96% development target not achieved.** This report distinguishes deployed, independently tested improvements from rejected research experiments, and the next work needed. The review covers the combined repository state following PRs #19, #20 and #21. No release or container publication is implied.

## 1. Original architecture and weaknesses

Visual is a local, tenant-scoped service. The existing accuracy-first pipeline uses a global scene/semantic stage, RT-DETR closed-category detection, Grounding DINO open queries, adaptive overlapping tiles, SigLIP crop/scene embeddings, native Florence-2 hypotheses and grounding, and SAM 2.1 masks for selected regions. Since [source specialization](SOURCE_SPECIALIZATION.md), OWLv2 handles broader categories separately from the preserved COCO detector output. Evidence and raw scores are distinguished; masks, region similarity, geometric relations, search/index management and asynchronous work are available. See [architecture](ARCHITECTURE.md) and [object intelligence](OBJECT_INTELLIGENCE.md).

Observed limitations:
- Small/persistently occluded instances and broad categories are missed. Global rescaling loses detail.
- Independent-looking zero-shot models sometimes agree on the wrong label or a large overextended box; confidences are not calibrated accuracy.
- Repeated proposals can duplicate physical objects; a painted depiction is not a physical object. Whole-object and part hierarchy needs more discriminative supervision.
- Raw candidates used to be hidden too aggressively by the default display. More visible candidates do not constitute improved raw inference.
- OCR formerly relied on a single downscaled global image, which can discard print detail.
- Historical benchmarks were too small and non-exhaustive to support general accuracy, mask AP or calibration claims.

## 2. Implemented foundations of the requested system

| Work | Implemented state | Verification |
|---|---|---|
| Local hybrid detection and geometry | Pinned RT-DETR, DINO, OWLv2, SigLIP, Florence-2, SAM 2.1; adaptive tile pipeline; separate evidence; no mandatory external AI API | Prior #13/#17 actual inference and regression reports |
| Visibility | More plausible strong primary detections in default overlay, still distinguish corroborated and provisional evidence | #18: 56→85 visible true positives on archived COCO20, visible recall 40.3→61.2%; raw predictions unchanged |
| Reproducible evaluation | [#19](https://github.com/SchBenedikt/visual/pull/19): frozen splits, source/hashes, matching, per-image FP, P/R/F1/FDR/duplicates, AP/AR by class/size, real masks, occlusion annotations, disjoint calibration/ECE, grouped intervals, resource reporting | 130 tests passed locally, all five PR CI jobs green, exact archived official COCO replay |
| Local OCR | [#20](https://github.com/SchBenedikt/visual/pull/20): overlapping detail crops, sparse global reading, bounded context readback, spatial deduplication, separate unconfirmed OCR hypotheses, OCR-only cache version | 107 non-inference tests locally; four PR CI jobs green; actual Tesseract tests |
| Product and API | [#21](https://github.com/SchBenedikt/visual/pull/21): multi-image upload and existing async batch API, private JSON/CSV/annotated JPEG exports, zoom, OCR evidence, measured benchmark dashboard, OpenAPI authentication | 110 non-inference tests, actual browser workflow smoke, four PR CI jobs green |
| Deployment | Existing CPU Docker/Compose and health checks; experimental pinned CUDA 13.2 Docker/Compose and manual build-only workflow | CPU Docker built/tested in CI; CUDA wheel metadata verified, GPU runtime not validated |
| Documentation | English README and architecture, installation/API/Web/security, [quality protocol](QUALITY_PROTOCOL.md), [OCR](OCR.md), [product validation](PRODUCT_INTEGRATION.md) | Source-linked measured artifacts and screenshot |

![Actual Streamlit benchmark dashboard using historical measured data, not simulated accuracy](assets/screenshots/product-benchmark.jpg)

The current pipeline retains a single automatic quality policy; options such as OCR, previews and people-region display are capabilities, not artificial accuracy/speed profiles. Generic person detection is not face identity recognition. Unconfirmed hypotheses are not represented as calibrated probabilities.

## 3. Baseline and independently measured object quality

Historical frozen official COCO validation subset: 20 independently selected images, 139 annotated object instances, class-aware IoU ≥ .50, raw detector score ≥ .50, exact recorded class mapping. The archived actual inference was replayed against the exact licensed annotations by the new evaluator; this is not new inference on the full COCO dataset.

| Metric | Measured on this scope | Target |
|---|---:|---:|
| Precision | 70.07% (96 TP / 41 FP) | ≥96% |
| Recall | 69.06% (96 TP / 43 FN) | ≥96% |
| F1 | 69.57% | ≥96% |
| False discovery rate | 29.93% | ≤4% |
| Small-object recall | 50.0% | ≥90% |
| Medium-object recall | 80.0% | — |
| Large-object recall | 85.7% | — |
| Custom mapped-box duplicate rate | 0.73% (1/137) | ≤1% |
| Official AP50 | 69.09% | report |
| Official AP50:95 | 59.01% | report |
| Official AP-small | 42.20% | report |
| Official AP-medium | 58.5% | report |
| Official AP-large | 75.5% | report |
| Official AR100 | 64.0% | report |
| Real explicitly occluded-object recall | Unmeasured | ≥90% |
| Real original-resolution mask AP | Unmeasured | report |
| Disjoint-split calibrated ECE | Unmeasured | report |

All 159 mapped localized closed-category predictions in the source-specialized paired inference were identical to the previous model output. Unmapped broad concepts were not scored by COCO. The fresh two-photo, non-exhaustive event diagnostic retained closed controls 2/2; selected broad targets improved 6→7/10, all selected targets 8→9/12. In the source-blinded 24-raw-row sample per model, correct labels 10→12, clearly wrong labels 13→9, indeterminate 1→3. These are small scoped samples, not estimates of universal recognition.

The full [quality archive replay](benchmarks/quality-archive-summary.json) includes raw/all-emitted diagnostics, class-level counts, size strata and failure categories. False positives are not automatically equated with background objects for datasets that may omit labels.

## 4. Tested research alternatives — not deployed

The following actual development trials were rejected when they did not meet their frozen accuracy/coverage gates. Results on previously seen development photos cannot establish a general operating point.

| Candidate | Actual observed result | Outcome |
|---|---|---|
| D-FINE X closed detector replacement (20-image paired test) | Raw AP .524235→.584057, AP-small .309971→.459673, P75.0→62.05%, R68.10→74.23% | Rejected: false positives doubled 37→74 |
| Unconditional OWLv2 / threshold adjustment | Improved selected event errors, but emitted COCO precision regressed | Rejected; specialized broad branch instead integrated in #17 |
| Six-crop dense detector supplement | Development target coverage 9→22/53, but fresh 3-photo target coverage 21→21/41; 34 extra raw boxes, 17 correct/2 wrong/15 indeterminate | Rejected: no independent coverage gain |
| SAM2 proposal-first geometry and semantic reranking | 94 true mask proposals on Jericho; 9/15 previously missed targets geometrically localized; best semantic selected 5→7/20; 15/27 clearly correct extra rows | Geometry promising; semantic quality gate failed |
| Stronger SigLIP2-large 384 region encoder and dual grounding | Jericho calibration accepted 12/13 clearly correct (92.3%); same fixed rule on Camden gave 4/8 (50.0%), expanded coverage 5/11 (45.5%), selected 11/33 unchanged | Rejected: calibration did not generalize |
| Official native [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) with grounded full/crop JSON and proposal-conditioned classification, then independent DINO/OWL localization | Direct held development raw labels: Jericho 24/78 correct, Camden 14/46 correct. Dual localization admitted 11 Jericho rows, only 4 distinct clearly correct new objects (36.36%), zero Camden admissions; combined selected 16→17/53 | Rejected: hallucinated/repeated labels and combined object geometry; 96% not attained; no unused holdout consumed |

Additional raw candidates were not accepted merely to meet an artificial completeness target. The last trial used pinned official Apache-2.0 weights locally, no external inference. Its native MPS phase took ~115–119 s per development image plus ~14 s regional classification; CPU independent verification took 259.45/82.24 s, peak measured process RSS ≤6.43 GB. All model bytes were local and removed only from the isolated failed experiment cache after completion. No VLM deployment or accuracy claim is made.

These results point to a persistent semantic recognition and training-data problem, not an isolated threshold problem. Tiny-region geometry has genuine promise but does not by itself identify what a region contains.

## 5. OCR and actual visual comparisons

See [OCR report](OCR.md). On a controlled 6000×4000 printed-text fixture, matching text words went from 2/19 to 19/19. On two separately frozen real photographs, selected words went from 0/10 to 2/10: two actual tiny words recovered and one incorrect additional fragment. The underlying object detector is unchanged by the OCR change; OCR requires the local Tesseract executable and configured language packs. Raw OCR hypotheses and bounded coverage metadata are distinguishable from ordinary searchable text. No generalized OCR precision is asserted.

The [source-specialization report](SOURCE_SPECIALIZATION.md) and [real-event gallery](REAL_EVENT_GALLERY_REPORT.md) document actual licensed photographs and selected-object comparisons with remaining errors. The screenshot above is the actual application rendering of measured historical results, not a model mockup. No original photographs or weights from the rejected trials are committed.

## 6. Resource and deployment limits

Prior frozen 20-image paired CPU warm median 24.94 s; additional source-specialization median 2.82 s, peak 5.120 GiB RSS. Large natural photos of ~42.7 MP were much slower (~72–243 s). Current camera path is bounded snapshot analysis, not continuous real-time recognition. OCR detail has a shared 90 s deadline, explicit partial completion and resource budgets. Independent OCR real-photo times 2.32→20.44 s and 1.91→26.32 s; controlled printed-word test 0.83→6.64 s.

Current engine supports local CPU, CUDA and native MPS device selection. CPU Docker CI verifies backend/frontend build and health startup; it does not prove all real inference workloads. CUDA Docker configuration is experimental: an actual GPU with a compatible driver and runtime still needs validation. No quantization speedup is claimed without quality comparison, no GHCR release was published, and no server deployment was performed.

## 7. Next work required for the 96% targets

1. **Collect the evaluation dataset first.** Apply [QUALITY_PROTOCOL.md](QUALITY_PROTOCOL.md): distinct training/development/calibration/validation/test capture groups, ten representative real-world strata and a proposed minimum of 600 independent final-test groups. Include complete labels and explicit occlusion/parts and masks where needed; existing tiny selected probes cannot establish 96%. Use exact hashes/licenses, near-duplicate controls, no private-photo collection without authorization.
2. **Train and evaluate a discriminative long-tail region classifier/detector.** Instead of adding another correlated zero-shot model, use appropriately licensed labeled LVIS/Open Images/Objects365 subsets, class-aware object and background negatives, hierarchy/part labels, hard visual confusions and region/context embeddings. Train only on independent training groups and compare to the frozen current baseline. A region-first SAM proposal stage is a candidate for discovering tiny objects; accept new labels only after true out-of-sample gains.
3. **Improve instance localization at dense scale.** Investigate multi-resolution proposal recall and supervised tile/context fusion with mask-IoU and explicit part vs whole rules. Measure per-image FP and duplicates as well as small/occluded recall. Use bounded iterative coverage and truthful abstention; don't count raw regions as recognized objects.
4. **Calibrate on a disjoint split.** Model/source-dependent raw scores are not probabilities. Fit and freeze a calibration strategy on labeled calibration groups, document its expected calibration error, then evaluate precision and recall at the same fixed operating point. Reject threshold-only gains that hide valid detections.
5. **Validate other modalities and hardware.** Exhaustive OCR word/error-rate fixtures, independent real mask AP, genuinely annotated relations/attributes/materials, CUDA build and actual GPU inference, MPS and CPU parity, and a larger library throughput test. Extend UI with measured rather than fictional results.

The 96% precision, recall and F1 goals remain development targets on a defined representative evaluation scope, not a guarantee about all images. The most useful current outcome is a reproducible quality gate, deployed product/operational improvements and documented failure evidence, with the remaining recognition tradeoffs explicitly visible.
