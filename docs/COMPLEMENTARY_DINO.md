# Complementary GroundingDINO proposals — controlled research

**Decision: reject the candidate.** A genuinely different local detector
recovers some correctly localized objects, but its precision loss fails the
predeclared quality gate on *both* independent splits. This research does not
alter production detection, model availability, confidence or default behavior.
It is not a claim that Visual has achieved its 96% precision/recall objective.

## Experiment and reproducibility

This addresses the geometry ceiling observed in the earlier [proposal verifier
pilot](PROPOSAL_VERIFIER.md) and [adaptive proposal research](ADAPTIVE_PROPOSALS.md).
Rather than adding more crops from one model, compare the pinned existing
RT-DETR R50 global + automatic uniform-tile baseline against a complementary
GroundingDINO Tiny generator with an identical fixed COCO class mapping.

- RT-DETR revision `df939e661d8c52e80608d1ec566561aabd25a4e7`, existing
  production automatic tile planning replayed at its .45 trigger. Both
  model pools retain native scores ≥ .30; operational comparison is at the
  same fixed .50 cutoff and IoU ≥ .50. AP is truncated by the retained .30
  proposals and mixed native source score ranking is not calibrated.
- GroundingDINO Tiny official pinned model
  [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71),
  revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`, Apache-2.0 according
  to the pinned upstream model metadata. Official safetensors download
  689,359,096 bytes, SHA-256
  `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`.
  The existing Visual registry downloaded only safetensors and required
  tokenizer/processor/config files, validated exact revision and manifest
  checksums, and loaded offline with `trust_remote_code=False`. No weights
  or source photos are distributed. The locally verified model manifest is
  included in the archive.
- One fixed joint 80-COCO-class prompt (195 tokenizer tokens, below the
  256-token limit) per image position. Inference uses the existing
  GroundingDINO implementation, .30 native box threshold and .25 text
  threshold. Only exact normalized class-name matches are mapped to COCO;
  unrecognized phrases are counted, never guessed or fuzzy-mapped.
- Two genuine passes per image: original and horizontal mirror. Transform
  mirrored coordinates back to original positions; require equal class and
  IoU ≥ .50 across views for the candidate. These are **correlated** views of
  one detector, not independent probabilities. The distinct model is
  complementary to RT-DETR. Class-aware suppression preserves strong RT-DETR
  rows exactly; only an overlapping weak (< .50) baseline duplicate may be
  replaced by an actual native ≥ .50 DINO prediction. No confidence averaging,
  inflation or threshold changes. A DINO-only and direct unmatched union
  control are reported diagnostically, not selectable alternate candidates.
- Frozen seed 20270105, 16 validation and 32 held-out image groups. Exclude
  1,198 known historical IDs, including the 72 adaptive experiment images,
  earlier verifier/classifier samples, and recorded image hashes and 64-bit
  dHashes. Re-screen historic image bytes in the same pinned public shard.
  Reject any exact duplicate or ≤4-bit dHash neighbor. New groups have unique
  image IDs and SHA-256s; minimum dHash distance 11 bits to screened previous
  images and 9 bits within the new groups. This guards known study overlap,
  not underlying foundation-model training exposure (RT-DETR was trained
  on COCO). There is no model fitting, threshold tuning or rule selection
  after validation or holdout.
- Gate separately on both splits, exactly as predeclared in the adaptive study:
  at least two additional true positives, non-decreasing precision, overall
  and small-object recall, and official AP50:95. If validation fails, run the
  unchanged holdout diagnostically; do not tune the candidate.
- Official COCO one-to-one fixed-score class-aware matching, crowd exclusions,
  AP/AR by size, paired group-bootstrap intervals and annotation-assisted
  maximum-cardinality geometric/class-aware oracle ceilings are archived.
  The latter are generous diagnostic upper bounds, not achieved accuracy.
  Occlusion-specific recall, masks, unconstrained open vocabulary, OCR,
  semantic scene analysis and full hybrid production performance are outside
  this closed-class research; do not infer them from these results.

The original data sources and annotation license are documented in the
[archived annotation license](benchmarks/complementary-dino/annotations.LICENSE.md).
The exact frozen rule is hashed before any inference; both selection and
annotation subset hashes, exact prediction rows, raw measurements, model
receipt and report are independently checked by the archive replay.

```bash
# Model directories are existing pinned local model-registry caches.
# Separate subprocesses keep only one detector resident at a time.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m scripts.evaluate_complementary_dino --phase freeze \
  --val val.parquet --annotations instances_val2017.json --models models --out work/dino
python -m scripts.evaluate_complementary_dino --phase baseline \
  --val val.parquet --annotations instances_val2017.json --models models --out work/dino
python -m scripts.evaluate_complementary_dino --phase dino \
  --val val.parquet --annotations instances_val2017.json --models models --out work/dino
python -m scripts.evaluate_complementary_dino --phase report \
  --val val.parquet --annotations instances_val2017.json --models models --out work/dino
python -m scripts.replay_complementary_dino docs/benchmarks/complementary-dino
```

The actual run stopped the first DINO subprocess after its completed validation
checkpoint and resumed the *same* frozen holdout in a new subprocess with
`scripts.run_complementary_dino_split --split test` and the identical
`--val`, `--annotations`, `--models`, `--out`, `--threads 2` arguments. It
atomically checkpoints every finished image so a bounded timeout cannot erase
all measurements. This operational change did not alter the frozen evaluation
function, image groups, thresholds or any inference rule. Resource peak for
DINO is measured in the resumed holdout process, not the interrupted validation
process. Baseline and DINO timing sums exclude model startup and are added
per image; they are not a separately measured end-to-end hybrid invocation.

## Measured results

| Metric | Validation RT-DETR | Validation + DINO | Held-out RT-DETR | Held-out + DINO |
| --- | ---: | ---: | ---: | ---: |
| Images / eligible instances | 16 / 118 | 16 / 118 | 32 / 220 | 32 / 220 |
| TP / FP / FN | 77 / 35 / 41 | 81 / 40 / 37 | 148 / 61 / 72 | 152 / 72 / 68 |
| Precision | 68.75% | 66.94% | 70.81% | 67.86% |
| Recall | 65.25% | 68.64% | 67.27% | 69.09% |
| F1 | 66.96% | 67.78% | 69.00% | 68.47% |
| AP50:95 | 57.67% | 62.03% | 60.84% | 61.81% |
| AP50 | 70.25% | 75.54% | 73.01% | 75.59% |
| Small-object recall | 46.94% | 51.02% | 48.19% | 48.19% |
| Medium-object recall | 75.56% | 80.00% | 69.44% | 73.61% |
| Large-object recall | 87.50% | 87.50% | 89.23% | 90.77% |
| False discovery rate | 31.25% | 33.06% | 29.19% | 32.14% |
| Total inference seconds | 66.97 | 533.39 | 139.28 | 1087.32 |
| Median seconds/image | 4.50 | 32.97 | 5.45 | 34.25 |
| P95 seconds/image | 6.19 | 37.10 | 6.12 | 37.68 |
| Total passes | 54 | 86 | 122 | 186 |
| Quality gate | — | **FAIL** | — | **FAIL** |

Validation recovers four additional objects but adds five false positives.
Held-out recovers four additional objects and adds eleven false positives;
precision drops 2.96 percentage points (paired 95% resample interval −5.34
 to −0.79 pp), recall rises 1.82 pp (0.00 to +4.19 pp), and F1 drops 0.53 pp
(−2.32 to +1.42 pp). There is no reliable F1 gain. DINO-alone on held-out
has 81.25% precision but only 41.36% recall; direct union gives 67.57%
precision and 68.18% recall, inferior to the corroborated union on these metrics.
The direct union was predeclared as diagnostic only. Both gates fail on
precision, despite greater AP and recall. Neither is enabled.

### Proposal geometry and remaining failure modes

| Raw proposal oracle | Validation baseline → augmented | Held-out baseline → augmented |
| --- | ---: | ---: |
| Geometric matching, all | 98 → 102 / 118 | 190 → 194 / 220 |
| Class-aware matching, all | 96 → 100 / 118 | 182 → 188 / 220 |
| Geometric matching, small | 32 → 35 / 49 | 60 → 63 / 83 |
| Accepted-pool geometric matching, all | 92 → 95 / 118 | 185 → 188 / 220 |
| Accepted-pool class-aware matching, all | 91 → 94 / 118 | 179 → 184 / 220 |

Held-out raw geometry ceiling grows 86.36% → 88.18%, and small geometric
ceiling 72.29% → 75.90%. Even perfect labeling of this expanded proposal
pool cannot reach 96% in this small sample. Of 539 mapped raw DINO rows
(global + mirrored), 224 corroborate; 31 net proposals survive union and
37 unrecognized phrases are dropped by strict taxonomy mapping. Positive
operating-point changes include two bananas, a bowl and a laptop. The
additional false positives include person, chairs and broccoli: for example,
photo #559707 has a perfectly matched baseline but DINO adds two small
broccoli fragments inside existing detections. Mirroring cannot resolve
part-versus-instance ambiguity. In #332845 DINO recovers a laptop missed
by RT-DETR, without extra false positives. Dense #520531 still misses ten
annotated instances in both systems. Unlabeled objects may count as official
false positives; report these as dataset matching results, not blanket claims
about every visible object.

The real CPU-only run used two threads, Torch 2.16.0+cpu and Transformers
5.27.1. Baseline process peak RSS 2.39 GB; DINO holdout process peak RSS 4.39 GB
(including data/model/runtime allocations). DINO added 466.42s across
validation and 948.05s across holdout (roughly 29–30s/image). Total measured
model-pass time across both systems/splits was about 27 minutes, excluding
setup, downloads and replay. No CUDA, MPS acceleration, mask or real camera
performance measurement was performed; do not generalize timings to other
hardware. The temporary model cache is separate from application models.

## Visual evidence and next step

Run `python -m scripts.illustrate_complementary_dino --val val.parquet
--annotations instances_val2017.json --trial work/dino --out work/dino-illustrations`
with the original local input files. Actual identical source images and all
operating-point predictions are drawn alongside COCO reference annotations;
magenta marks additional native DINO detections. Two held-out extremes
(#332845 laptop recovered and #559707 broccoli duplicate fragments) use neutral
schematics with actual coordinates only because those source-photo licenses
are restrictive. The licensed dense holdout image (#520531) and two separately
labeled licensed validation cases (#416170 plant recovered, #342367 duplicate
tie) are genuine photos. These examples are illustrative post-hoc selections,
not extra validation. The archive retains their source/license reference but
no photo pixels. Adaptations must comply with individual source licenses.

Do **not** solve this by reducing confidence thresholds or selecting the
better-looking examples. A future validation-only experiment could train a
source-aware part/whole and instance-boundary verifier on *different* data,
measure contained-fragment suppression separately from legitimate adjacent
same-class objects, and assess semantic region consistency before any new
union is enabled. The distinct DINO generator added some geometry, but the
remaining proposal ceiling and high false discovery rate demonstrate that
another source alone is not sufficient. Any subsequent gate must use newly
frozen, independent data and eventually a representative full-pipeline,
open-vocabulary evaluation before claiming a general product accuracy gain.
