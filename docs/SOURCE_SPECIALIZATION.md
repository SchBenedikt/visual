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
