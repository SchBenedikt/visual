# Real Engine integration of frozen multiview admission

**Research-only integration; no production defaults have changed.** This is a
follow-up to [the frozen multiview proposal study](MULTIVIEW_ADMISSION.md).
The earlier branch pilot ranked RT-DETR proposals before downstream stages;
that alone did not establish the quality of Visual's actual user-visible
results. This experiment runs the real `Engine.analyze()` path used by media
jobs. A private subclass substitutes only the localized primary branch;
production `Engine` retains its existing default behavior. The optional
open-vocabulary branches, their fusion and crop evidence, semantic tags,
embedding indexes, display policy and progress handling are shared unchanged.
There is no new user-selectable quality profile or API option.

## Fixed candidate and protocol

The candidate is the previously fitted 94-feature logistic head, checksum
`d792624800b0d135fdf89b4234142b08ac474decb41613312d936a3ee6fdeb14`.
The .50 learned-logit blend and .45 admission threshold are unchanged from the
prior frozen validation rule. Full-coverage fine crops have the same maximum
six-pass budget. The real production baseline admits native RT-DETR scores
≥ .45 and uses the existing adaptive uniform tile plan. This differs from
previous closed-branch metric threshold .50. Do not mix the reported rates.

The admission rank is separate from the raw detector score. Changing `score`
or `score_type` would silently change downstream model fusion, conflict
suppression and the default overlay policy; no such substitution is made.
Native score, uncertainty, source/model/revision, class and box geometry are
preserved. The actual integrated result, *not* the standalone pilot's
reranked scores, is evaluated. The existing people-region accessory hints use
exactly the previous .45 global set. Explicit alternate detector, tile,
threshold or people-control settings fall back to the original branch;
research admission is not publicly selectable or enabled for normal jobs.

The test uses the real production `Engine.analyze(path, '.jpg', Options())`
media decoding, primary inference, crop assessment, global semantic features,
image embedding, selected object-region embeddings and progress. Run the exact
mandatory-model path with the installed verified RT-DETR and SigLIP. Use
sequential native model instances shared via one model cache (not two copies
of weights) and alternate baseline-first/candidate-first by capture index.
Peak process RSS and actual per-image wall time include all enabled pipeline
stages, not just detector calls; the first validation sample includes cold
initialization. Report detector passes and region embedding counts. Optional
models are missing; explicitly fail closed if a different installed model
configuration is detected in this particular frozen experiment.

The disjoint, deterministic sample (seed `20270107`) is **16 validation and 24
held-out COCO val2017 capture groups**. Image IDs, source checksums and dHash
within four bits are excluded across all archived previous studies including
all train/validation/test groups of the previous multiview trial. No refit,
threshold adjustment or new test-derived selection. The sample is modest and
COCO is publicly exposed to foundation model training; it is not universal
unseen imagery. Source shard and annotations are pinned. The frozen selection
SHA `9f95fc5629693232d6cdbfba8489d05dd2b0253b9976d9fe467dbeec0194305e`
and protocol SHA `447537fa9a893701dc1d6625d761600eb79aec2cd34912e14d48a3cfa8f1265e`
were written before model inference. Predictions are atomically checkpointed
per pair. No source pixels or weights are committed.

Score two views independently: all emitted, localized COCO-mapped rows and
the exact `visible_localized()` policy used by the current application overlay.
Every emitted row in each view is included (threshold zero after upstream
admission). Official COCO score-ordered matching with ignore/crowd rules,
class-aware IoU ≥ .50, AP50:95, small recall, paired bootstrap intervals and
raw-score/match agreement metrics. Count unknown localized categories without
asserting that COCO's restricted labels score them correctly. AP is on admitted
rows only; unlike a full score sweep, rejected proposals cannot be recovered
in AP. Gate both views on both splits: ≥2 additional matched true-positive
instances and non-decreasing precision, overall recall, small-object recall,
and AP. For this installed configuration, nonlocalized semantics must remain
identical and global embeddings numerically consistent. Once frozen, do not
alter these requirements. Even passing all mandatory-model gates cannot
certify the full optional hybrid.

## Installed models and precise resource limitation

Verified local RT-DETR manifest SHA
`fb17d539ed8784f1dc4257ebd7fef8e965142059b179f8cf02a1726a31f88f34`, and
SigLIP manifest SHA
`0e80798603a242dd278c38cab7d4935bcdc24b2d46e5120b37c630df96c62f83`.
The actual production registry verifies local file checksums and loads native
safetensors only. Missing optional model storage was independently measured
from pinned official Hugging Face model metadata (`?blobs=true`), summing
exactly the top-level files the existing verified downloader accepts, not
fetching the weights:

| Pinned model repository and revision | Registry download size | Model card license metadata |
|---|---:|---|
| [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71) | 690,305,545 B | Apache-2.0 |
| [OWLv2 base ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble/tree/cfd3195ba4ea9592eec887ded089f4c08eff231d) | 621,505,532 B | Apache-2.0 |
| [Florence-2 base](https://huggingface.co/florence-community/Florence-2-base/tree/00921df66db728a9ceb750f5eca43e5c203a2051) | 468,554,144 B | MIT |
| [SAM2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) | 155,915,242 B | Apache-2.0 |
| Total | 1,936,280,463 B | Existing pinned registry choices |

Only ~502 MB was free on shared storage before inference. Grounding DINO alone
exceeds the free space; acquiring all optional checkpoints or consuming the
remaining workspace would be unsafe. No model downloads were made. The
optional DINO/OWL control flow and distinct non-COCO classes are covered by
structural tests using explicit fixtures; **those are not real model results**.
SAM masks, localized open-vocabulary quality, generative corroboration,
exhaustively annotated rare objects/parts, explicit occlusion, GPU and MPS are
not measured by this experiment. Full optional hybrid qualification must run
on adequately provisioned hardware and a larger, independently annotated set
with frozen capture groups. Confirm exact model-weight/code licensing before
any additional redistribution (no model weights redistributed in this trial).

## Reproduction

Use local pinned public `val.parquet` and `instances_val2017.json` (exact SHA
from the preceding studies) and existing RT-DETR/SigLIP model cache. Python,
Torch CPU and Transformers versions match the prior trial; use the optional
web dependency because visibility is evaluated by the same UI helper. Evidence
replay requires `pycocotools==2.0.11` but not weights or source image bytes.

```bash
python -m scripts.evaluate_integrated_multiview --val val.parquet \
  --annotations instances_val2017.json --captures work/integrated-captures --prepare-only
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2 \
python -m scripts.evaluate_integrated_multiview --val val.parquet \
  --annotations instances_val2017.json --captures work/integrated-captures \
  --models models --out work/integrated-trial --threads 2
```

## Next separately frozen experiment: corroborate, do not replace

The standalone RF-DETR study had stronger operating precision but inferior
validation AP as a replacement. A distinct hypothesis is that its native
geometry can *corroborate existing primary boxes for default overlay* without
unioning its extra detections, changing primary score semantics, requiring
face/identity embeddings or relabeling unsupported hypotheses as confirmed.
The current frozen test images are diagnostic only and will not be used as
training, validation, threshold selection or new test samples.

1. Select new image groups before inference, excluding all archived image
   IDs, exact source hashes and near-duplicate dHashes including this integrated
   trial. Fresh disjoint training/validation/test groups. Use actual native
   RT-DETR + SigLIP mandatory-pipeline outputs, native pinned RF-DETR global
   boxes, exact matching labels, and official ignore/crowd handling.
2. Learn from **hidden existing proposals**, both matched and incorrect,
   including unassessed people and small objects. Features: same-category
   best independent RF IoU and native score; native original score; box area,
   aspect and crop truncation; competing-class overlap; independent crop
   semantic margin only where assessed; explicit missing-evidence flags. No
   person embeddings/identity, perfect GT crops, image identifiers, filenames
   or target-aware prompts. Existing visibility accepted rows are untouched;
   promote only corroborated hidden proposals, never add RF-only geometry.
3. Compare a frozen independent RF correspondence rule, learned admission and
   same-pool native-threshold control on validation groups. Keep class/size
   strata, person and nonperson error summaries, separate geometric coverage
   and class assignment. Test the frozen selection only on unused held-out
   groups. Scores remain native, class-aware matches carry explicit independent
   evidence rather than synthesized probabilities. Strong crop contradictions,
   duplicate overlap, edge fragments and competing classes require actual
   conflict evidence; simply lowering the default native threshold is not
   a qualifying candidate. Report all results, including controls that fail.
4. Require higher true-positive count plus non-decreasing precision, recall,
   small recall and AP on the default-visible subset, emitted-box invariance,
   unchanged global embeddings/semantics and no new raw box detections.
   Report paired image-group intervals, official AP on both views and raw
   score-match agreement. Full hybrid open-vocabulary evidence still requires
   optional checkpoints, substantially larger independently annotated scenes,
   rare classes, occlusion flags and mask labels. Do not enable a partial
   candidate before these gates qualify it.

## Actual paired results (frozen trial complete)

**Do not enable the learned primary policy.** It reduced false-positive
emissions substantially on the fresh test, but also reduced emitted recall,
small recall and AP; the validation check had already failed. The visible
subset improved on test but not sufficiently on validation. Both views on
both splits are required. No optional model pipeline qualification occurred.

| Fixed emitted/visible operating sets | Precision | Recall | F1 | Small recall | AP50:95 | TP/FP/FN |
|---|---:|---:|---:|---:|---:|---:|
| Validation emitted baseline (16 images/105 targets) | 71.70% | 72.38% | 72.04% | 68.85% | 50.03% | 76/30/29 |
| Validation emitted learned | 74.74% | 67.62% | 71.00% | 63.93% | 43.89% | 71/24/34 |
| Validation visible baseline | 81.67% | 46.67% | 59.39% | 27.87% | 42.44% | 49/11/56 |
| Validation visible learned | 85.96% | 46.67% | 60.49% | 31.15% | 40.13% | 49/8/56 |
| Test emitted baseline (24 images/143 targets) | 59.44% | 74.83% | 66.25% | 50.00% | 65.81% | 107/73/36 |
| Test emitted learned | 76.09% | 73.43% | 74.73% | 47.73% | 65.22% | 105/33/38 |
| Test visible baseline | 86.14% | 60.84% | 71.31% | 22.73% | 62.76% | 87/14/56 |
| Test visible learned | 89.00% | 62.24% | 73.25% | 27.27% | 63.31% | 89/11/54 |

Held-out emitted false discovery rate falls 40.56→23.91%; default-visible
13.86→11.00%. Paired 10,000-image-resample emitted F1 delta +8.48 percentage
points [95% interval +4.93,+12.00], precision +16.65 [+10.42,+22.65] and recall
-1.40 [-4.14,+1.40]. Default-visible F1 +1.94 [+0.55,+3.52], precision +2.86
[+0.13,+5.05] and recall +1.40 [0.00,+3.45]. These are point estimates and
paired intervals on small capture groups, not broad accuracy certification.

| Held-out official AP by emitted/visible set | AP50 | AP small | AP medium | AP large |
|---|---:|---:|---:|---:|
| Emitted baseline | 82.59% | 41.65% | 67.29% | 75.46% |
| Emitted learned | 81.66% | 40.35% | 66.31% | 75.35% |
| Visible baseline | 77.13% | 27.17% | 60.78% | 74.90% |
| Visible learned | 78.37% | 31.59% | 60.54% | 74.90% |

Raw score/match agreement (descriptive ECE/Brier, not a calibrated probability
claim) improves on emitted rows .1901/.1685→.1212/.1390 and visible rows
.0944/.0831→.0747/.0772; the admitted sets differ, so this is not a proper
same-candidate calibration comparison. There are no unmapped localized rows
in the installed mandatory-only run. Optional open-vocabulary stages are
missing, not evaluated.

The real downstream invariants hold on all 40 capture groups: identical
nonlocalized semantics and consistent global embedding. Existing region
embeddings were recalculated from actual selected rows, with indices and
vector hashes preserved in the archive (142→104 held-out region embeddings).
CPU two-thread total held-out actual `Engine.analyze` wall time 153.19→346.22s,
median 7.32→16.37s, P95 11.97→18.57s; passes 82→226. Peak RSS of the shared
native process is 1.94 GiB. Resource overhead is real; no repeated model copies
were loaded. Validation included cold startup, median 7.71→15.20s, total
143.53→230.60s. The optional branch coverage remains the precisely documented
storage blocker. Both actual mandatory models were loaded successfully, with
existing Transformers warning about deprecated `use_fast` and unused SigLIP
BOS/EOS config indices; no silently substituted weights.

### Why correct localized objects are not visible

`default_visible()` shows crop-supported/cross-detector localized results or
strong primary-model-only evidence subject to the actual exclusions. A raw
box might be correct but lack sufficient supporting evidence. The archived
post-hoc diagnostic compares exact official matched ground-truth IDs before
and after the unchanged overlay policy; it is not based on manually labeled
or estimated boxes. In validation, 27 of 76 baseline matched targets were
hidden, ten intentionally unassessed people and seventeen ambiguous crop
candidates. All 27 failed the native ≥ .75 strong-primary convention. Nineteen
unmatched boxes were also hidden. The primary candidate left 22 matched
targets hidden (10 people) and 16 unmatched hidden boxes.

On held-out test images, baseline emitted 107 matched targets and showed 87:
all 20 lost targets had an actual hidden matched detection; eight were people
without crop embeddings, twelve candidate-level evidence, all 20 below the
native strong-primary score convention and one internal-edge fragment. There
were also **59 hidden unmatched predictions** (53 crop candidates and six
unassessed people). Learned primary retained 105 matches and showed 89; 16
matched targets remained hidden (eight people, eight ambiguous candidates),
22 unmatched boxes remained hidden. Matching order did not create an alternate
visible-only match in these subsets. Thus simply showing every low-score box
would introduce many false detections. Genuine independent localization
corroboration, not another score threshold adjustment, is the next research
question documented above. No new operating threshold has been selected using
these validation or held-out outputs.

### Reproducible evidence

```bash
OPENBLAS_NUM_THREADS=1 python -m scripts.replay_integrated_multiview docs/benchmarks/integrated-multiview
python -m scripts.analyze_integrated_visibility docs/benchmarks/integrated-multiview --output /tmp/visibility.json
```

The archive includes exact output rows, model manifests, selection, progress,
region embedding digests, native scores and the complete split metrics.
`illustrations-reference.json` identifies the real diagnostic before/after
comparisons. Photo `Cat Considers Canada Dry` by Consumerist Dot Com,
[original Flickr source](https://www.flickr.com/photos/consumerist/1800134882/),
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), is adapted by adding
actual detection/reference overlays. Other selected examples omit original
pixels because individual photographer attribution was not verified. These
examples illustrate measured behavior and are not another independent test.
