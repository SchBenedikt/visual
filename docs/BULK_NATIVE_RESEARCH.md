# Large native multi-source and full-hybrid quality protocol

This research harness deliberately does **not** change production recognition.
The preceding small independent RF corroboration experiment found genuinely
recoverable hidden detections but did not satisfy the deployment gate. The
next experiment trains on substantially more **actual model proposals**, not
perfect annotation crops or further test-threshold edits. The target of 90%+
precision and recall is a development objective, not a result.

## Large frozen localization study

- 544 capture groups: **320 training, 96 validation, 128 held-out**, deterministic
  seed `20270109`. Use the same exact pinned public COCO second validation
  shard (`fa7fcf60b688c5555b92778ca9654da9400c72d1612b09f3a094a18266e8d859`)
  and annotation mirror (`e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`).
  Exclude every archived prior group, exact image SHA and near-duplicate dHash
  within 4 bits. The actual prepared selection SHA is
  `9339faf339653379fc6874b15d0c9e6973a1b0344297ad25ac8207fda77cc247`.
  These are disjoint image groups, not proof of unseen foundation-model training
  data; COCO's restricted labels do not establish open-vocabulary performance.
- Primary: pinned real RT-DETR at native floor .30. Reproduce the existing
  .45 baseline and adaptive uniform tile plan; preserve all raw candidate rows
  and geometry. Add a bounded full-coverage 224-pixel fine grid, at most six
  extra distinct passes. Run independently pinned Apache-2.0 RF-DETR-Large on
  global and the same fine grid, with at most seven additional passes. At most
  23 primary/independent detector passes per image (usually fewer). Exact
  model scores, classes and geometry are preserved; never inflate confidence
  or generate boxes from annotations. Class-aware existing fusion and native
  source metadata retained. Record geometric/class-aware/small oracle before
  and after fusion, not as achieved quality.
- Fit the L2-regularized 94-feature logistic rank on **actual fused proposals**
  from training groups with official COCO class-aware one-to-one matching
  (IoU .50, crowd/ignored/cap handling). Features include the 80 fixed class
  indicators, native score, normalized box geometry/crop edge, model/view
  source, actual same-class independent-model and other-view overlap/score,
  competing class overlap and distinct supporting views. No GT geometry,
  image IDs, filenames, person identity or face embeddings as model inputs.
  Training count is measured, not assumed; 320 images should provide many
  more actual positive/hard-negative proposals but may still be insufficient
  for individual rare categories.
- Frozen validation grid: learned-logit blends .50 or 1.0; rank cutoffs .30,
  .40, .45, .50, .55, .60, .65, .70, .75, .80. Same raw-expanded-pool threshold
  controls use exactly the same cutoffs with zero learned weight. Select on
  validation gate, then F1, AP, lower learned weight, higher cutoff; no test
  selection. Every kept row retains the original native model score and
  class/box; an independent rank field is experimental, not calibrated.
  Gate on both validation/test: **at least 5 extra matched targets**, no
  reduction in precision, recall, small-object recall or official AP50:95.
  AP is on admitted rows, not unseen rejected boxes. Archive all per-image
  predictions, matching counts, class counts, paired bootstrap intervals,
  score/match agreement, actual model passes/time and peak process RSS.

## Native hardware preflight and full optional hybrid

The primary feasibility smoke runs on an exact previously used public training
image outside the new groups, without any accuracy claim. Verify native actual
model operations on a configured MPS device or explicitly measured CPU fallback.
Use process-only memory watermarks and a bounded thread setting. Native model
and code revisions, SHA hashes and model card licensing are verified locally;
no weights are included in Git. The existing pinned RT-DETR, SigLIP, Grounding
DINO, OWLv2, SAM2.1 cards declare Apache-2.0 and Florence-2 MIT; RF-DETR-Large
Apache-2.0 is separately verified against its [official pinned model card](https://huggingface.co/Roboflow/rf-detr-large/tree/f62f7dd5252b61097cbace33886045816dadbde9)
and [upstream size-specific licenses](https://github.com/roboflow/rf-detr#license).
No restricted XL checkpoint is downloaded.

Perform the separate full-optional smoke with native Grounding DINO, OWLv2,
Florence-2, SigLIP and RT-DETR on the same prior public image. SAM2.1 is an
on-demand segmentation smoke, not an automatic default detection stage; unload
local model residency before testing SAM to avoid overcommit. Verify actual
model stages and fail closed if an optional model silently falls back or is
missing. Model loading is local only; no external inference API.

Before any inference on new groups, freeze the **scope selection rule**: if the full
native smoke succeeds on MPS at <=30 seconds, select `full` (all 96 val/128 test);
otherwise a successfully measured CPU/MPS smoke selects `bounded` (first 32/48
groups of the respective independently frozen splits). A failed smoke does not
qualify. The primary protocol pins actual mandatory model files and the precise
planned optional revisions; the separate hybrid protocol pins the verified
actual optional manifests and completed smoke before paired inference.
The scope is a research evaluation resource limit, not a user-facing quality
mode or an outcome-selected subset. The primary protocol hashes the precise
hybrid and smoke software. After native primary validation choice is frozen,
use the captured **actual native primary outputs** at the production Engine
localization seam and run all shared downstream native full optional stages
for both baseline and candidate. The same decoded image dimensions and
original people-region cues must be maintained; no identity processing. No
extra primary inference duplication; measure actual primary and downstream
wall times separately. Compare actual emitted and exact default-visible
COCO-mapped localized results on both groups, with the same quality gate.
Count unmapped/open classes separately rather than pretending COCO evaluates
them. No production activation even after this restricted quality gate until
larger real-world independent open-label/occlusion/mask validation and hardware
regression qualification. The full optional test is not a segmentation AP
or broad open-vocabulary accuracy claim.

## Bounded resumable operation

Use an isolated research workspace with local virtualenv/caches, models,
public data, and output directories. On macOS, protect at least 5 GiB free
internal Data storage and 15 GiB research volume capacity; no system-level
packages or persistent system settings. Stream parquet in batches of 24,
write exact capture bytes atomically, verify all existing byte checksums on
resume, checkpoint one complete image/paired image at a time, and stop after
specified maximum new groups or wall-clock budget. No incomplete split
metrics may be emitted. Resume only if the exact frozen protocol, hashes,
head and validation choice match; never alter a held-out choice. All source
pixels remain local. These large raw artifacts should remain in a dedicated
verified result archive rather than bloating Git; the harness and summary are
reproducible from public source and pinned model hashes.

```bash
# Acquire the exact public dataset/model files into the research volume:
python -m scripts.fetch_bulk_native --root work
python -m scripts.fetch_bulk_native --root work --verify-only
# All model and dataset inputs must already be locally checksum verified.
python -m scripts.evaluate_bulk_multisource --val val.parquet \
  --annotations instances_val2017.json --captures work/bulk-captures --prepare-only
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 \
python -m scripts.smoke_bulk_native --val val.parquet --models models \
  --device mps --primary-only --output work/native-primary-smoke.json
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 \
python -m scripts.smoke_bulk_native --val val.parquet --models models \
  --device mps --output work/native-full-smoke.json
# Use the predeclared hardware-only scope criterion. Reuse identical arguments
# for checkpoint resume. Do not start simultaneous native GPU analysis jobs.
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 \
python -m scripts.evaluate_bulk_multisource --val val.parquet \
  --annotations instances_val2017.json --captures work/bulk-captures \
  --models models --out work/bulk-primary --device mps --threads 3 \
  --hybrid-scope smoke --hybrid-device smoke --max-seconds 21600
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 \
python -m scripts.evaluate_bulk_hybrid --captures work/bulk-captures \
  --primary work/bulk-primary --models models --out work/bulk-hybrid \
  --smoke-result work/native-full-smoke.json \
  --device mps --threads 3 --max-seconds 21600
# Offline replay of actual result archive, no model loading:
python -m scripts.replay_bulk_multisource --captures work/bulk-captures \
  --primary work/bulk-primary --hybrid work/bulk-hybrid
```

## Measured native results (2027-01-02)

Actual M4 Pro, 24 GB unified memory, Torch 2.16.0 MPS; CPU fallback disabled.
The offline verification accepted all pinned model and dataset hashes. The 320
training groups produced 6,008 fused real proposals: 1,836 matched positives,
3,678 hard/background/wrong/duplicate negatives and 494 ignored/capped rows.
The frozen candidate blends .50 logistic rank and native score in logit space,
cutoff .45. The independently chosen raw control uses cutoff .55. Neither
choice was changed after held-out inference started.

| Split / approach | TP | FP | Precision | Recall | F1 | Small recall | AP50:95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation baseline | 468 | 238 | 66.29% | 71.45% | 68.77% | 60.53% | 54.02% |
| Validation learned | 475 | 176 | 72.96% | 72.52% | 72.74% | 61.51% | 56.55% |
| Validation raw control | 474 | 228 | 67.52% | 72.37% | 69.86% | 59.54% | 57.28% |
| Test baseline | 730 | 333 | 68.67% | 69.86% | 69.26% | 51.95% | 49.82% |
| Test learned | 732 | 210 | 77.71% | 70.05% | 73.68% | 54.00% | 50.42% |
| Test raw control | 721 | 271 | 72.68% | 69.00% | 70.79% | 51.72% | 51.92% |

**Validation gate passed; held-out gate failed** only because the net matched
increase was +2 rather than the predeclared +5. The candidate removes 123 false
positives on held-out images and gains 9 small-object matches, but these are
partly offset by other strata. Paired 10,000-image-group bootstrap estimated
precision gain +9.03 percentage points (95% interval +6.72 to +11.55), F1 gain
+4.42 pp (+2.90 to +6.02), and recall gain +0.19 pp (-1.66 to +1.87). Native
score/match agreement ECE became .0475 from .0765, Brier .1394 from .1590. These
are not claims of calibrated confidence. 128 test images contained 1,045
eligible targets; the baseline median primary time was .243 s vs .812 s for the
candidate (5 vs 18 median passes); process peak RSS 571,490,304 bytes. RSS does
not include all GPU/unified allocations.

The expanded raw geometry ceiling is 89.86% overall and class-aware 88.33%,
with 77.12% small class-aware. Existing fusion lowers that to 85.07% overall and
74.83% small. Stronger proposal geometry/recall and evidence-preserving fusion
remain prerequisites for 90–96% achieved recall. A rank head alone cannot create
missing boxes. No test threshold is retuned and production is unchanged.

Full optional MPS smoke (previously used public training image only) succeeded
with all actual native default stages, 23.58 s cold; SAM2.1 separate native mask
prompt succeeded in 1.57 s (640x480, 921 run counts). The predeclared hardware
criterion therefore selected full 96+128 paired groups. The first paired
validation image was checkpointed, then the built-in internal macOS Data volume
5 GiB reserve stopped the run. Even external caches cannot prevent OS-managed
memory/temporary disk consumption. The full-hybrid trial is **incomplete** and
no aggregate hybrid score is reported. The included pair and exact frozen
protocol enable genuine restart on adequate hardware; the smoke does not prove
quality or segmentation accuracy. Do not mix results across different devices
or change the frozen scope based on recognition outcomes. No system settings,
user files, or unrelated caches were altered.

See `docs/benchmarks/bulk-native/` for the exact selection, annotations license,
model pins, frozen protocol, choice, fitted head, score/size/class/interval
report, all validation-grid outcomes and smoke/partial hybrid evidence. The
[compressed raw replay archive](benchmarks/bulk-native/raw-replay.tar.gz)
contains the full actual train/validation/test rows needed for independent
offline replay, with no source pixels, model weights, user paths, metadata or
AppleDouble files. Its deterministic tar header metadata is empty/zero and its
member SHA-256 values are pinned in the manifest. An independent cloud CPU
replay checked the frozen trained head, all validation-grid outcomes and all
completed native primary metrics. CI performs the same offline replay without
model weights.

```bash
work=$(mktemp -d)
python -m scripts.verify_bulk_archive \
  --archive docs/benchmarks/bulk-native/raw-replay.tar.gz \
  --manifest docs/benchmarks/bulk-native/manifest.json --out "$work"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m scripts.replay_bulk_multisource \
  --captures "$work/data/bulk-captures" --primary "$work/runs/bulk-primary"
```
