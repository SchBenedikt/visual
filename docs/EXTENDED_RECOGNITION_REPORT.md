# Automatic visual understanding: implementation and measured verification

2026-12-31. Baseline: `ef8cc3595bbce25d082c86b72b12422b3d4f900c`, the preceding
main revision. This revision retains the existing database, API routes,
SigLIP embedding version, durable queue and tenant boundaries. It does not
replace a measured system with an untested generative architecture.

## Actual implementation

- English-only UI with one automatic pipeline; legacy profile inputs normalize
  to the identical quality and pipeline hash. Existing stored profile labels
  remain readable. Default analysis uses global RT-DETR, bounded adaptive
  overlapping tiles, local SigLIP concept retrieval and Grounding DINO Tiny.
- Six concrete vocabulary groups include artworks, architecture, brick walls,
  vegetation, headphones, sunglasses, everyday household/technical items.
  A larger catalog of local concepts is ranked per image by SigLIP, then the
  top eight candidate phrases are grounded. There is no unlimited generative
  discovery; ranking scores are not predictions. The initial absolute proposal
  gate returned zero concepts on both test images despite visually relevant
  top-ranked phrases, so it was replaced with bounded ranking and independent
  grounding.
- A focused single-phrase sunglasses pass in a large generic-person region
  uses ordinary object rectangles, not face detection, identification,
  biometric embeddings, or inference from facial features. Person boxes can
  be disabled and are hidden by default in the UI. Face remains independent.
- Narrow literal synonym/alias normalization, normalized box geometry,
  same-class NMS, source provenance and high-overlap contradiction suppression.
  Cup/mug share one category; distinct classes and part/whole relationships
  are not merged. Cross-model raw scores are not averaged. A generic full-frame
  painting false positive is suppressed rather than asserted as localized art.
- Separate material hypotheses, raw semantic alternatives and grounded-source
  provenance; physical material composition is not verified. English UI
  separates localized objects from unlocalized material/scene hypotheses.
- Native setup/start/doctor and Compose one-shot initialization verify
  checkpoint manifests; corrupt installed weights fail rather than being
  silently overwritten. No provider receives photos. Docker build and GHCR
  publishing are configured, not performed locally.

## Actual public input comparison

Same existing AI-generated park JPEG (1536 × 1024); same macOS ARM64 CPU and
four PyTorch threads, same pinned model weights, cold first-call timing.
The previous commit was extracted to an isolated local directory and run with
its actual default options. The new pipeline was run with its normal defaults
and required extended model (available). Model loading is included; timings
are one observation each, not a statistically controlled throughput estimate.

| Metric | Previous main | Automatic pipeline |
| --- | ---: | ---: |
| Wall-clock | 8.425 s | 19.085 s |
| Detector passes | 5 | 19 |
| Localized candidates | 10 | 31 |
| Selected targets matched at class-aware IoU ≥ .5 | 7/10 | 10/10 |

The [selected annotations](assets/demo/park-annotations.json) cover only ten
clearly chosen visible targets and were prepared after exploratory testing,
so the result is optimistic and not independent or exhaustive dataset ground
truth. The three newly localized selected targets are tree trunk (IoU .944),
main branch (.921), and saucer/plate (.791). Grounding DINO also localized
grass, building, windows and other context candidates. Actual full predictions,
raw normalized coordinates, sources and scores are in
[paired public JSON](benchmarks/extended-park-paired.json). New runtime peak RSS
was 3.69 GB (macOS byte units, measured process peak).

False-positive analysis: early DINO labelled the bird as insect, bicycle as
tractor, cup as both mug/cup, and nearly the whole image as painting. The
narrow conflict rule rejected insect/bird and tractor/bicycle at high overlap
with a strong RT-DETR candidate; the literal cup/mug alias merged duplicates.
These corrections are recorded in the raw diagnostic metadata. False positives
remain: picnic table labelled desk/tablecloth, bicycle rack labelled server
rack, and stone/masonry wall possibly labelled brick. They are uncertain
hypotheses and must not be interpreted as verified objects or material.
Some extra bounding boxes overlap or are incomplete. More detections do not
mean all detections are correct.

Re-score the recorded public data or generate a new local measurement:

```bash
visual ensure-models
python -m scripts.evaluate_extended_demo --models models \
  --output /tmp/visual-extended-demo.json
```

For repeatable old-commit comparison, extract the baseline via `git archive`
to a separate directory and run the same script with that directory first
on `PYTHONPATH`, the same model path and public image. Use `--input-report`
and `--baseline-report` to score existing real inference JSON against the
same visible annotations.

## Private qualitative check

An authorized, already annotated private example was tested entirely offline
to investigate the requested background and accessory categories. Its preexisting
overlays make it unsuitable as independent evaluation ground truth. The image,
private predictions, derived coordinates and metrics are deliberately excluded
from this public repository.

## Verification and limitations

- 48 non-inference tests passed, one skipped (local optional fixture/tool).
  Two real inference tests passed separately with verified pinned weights and
  the public demo: actual API queue, embedding and authenticated search.
- On this macOS ARM64 environment, importing FAISS then PyTorch in the same
  pytest process caused a native abort; separate process runs succeeded.
  Linux CI runs unit and inference audit separately. This native-library
  interaction remains an unresolved macOS optional-dependency limitation.
- Actual local browser captures use a synthetic-only demo tenant. No model
  weights, private photos or credentials are tracked.
- Docker CLI unavailable on this Mac; local Docker builds and multiarch/GPU
  execution are unverified. CI must verify container builds. Exact Linux CPU
  constraints remain; no quantization or GPU throughput claims.
- COCO paired small-object diagnostics and million-record synthetic storage
  reports from earlier revisions remain available. No new LVIS/Open Images/
  ADE20K/mAP/AP75, segmentation, long-duration/large real-library, or hardware
  comparison was run. No universal precision/recall, 99.9% claim or physical
  material certainty. No unrestricted caption generation, pixel masks,
  scene graph, or regional searchable embeddings implemented. See
  [model research](MODELS.md) for evaluated architecture choices and constraints.
