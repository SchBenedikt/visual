# Source specialization: frozen independent acceptance protocol

Baseline: unchanged main `de2ffa7e340f595ee4c0f20adbf65386af35707d`, tree identical
 to archived `6e7fe40d1b5c4059c1dabb04d11da7b910c6379a`.

Selection/design uses previously reviewed development event market/DJ and
DEV12 COCO seed20270104 only. Strict source specialization preserves all exact
baseline COCO mapped localized predictions (category, normalized geometry, raw
score, model and revision), and explicit custom requests. Broad non-COCO
localized rows use the actual native OWLv2 branch including independently
localized Florence proposals. No D-FINE replacement or novel closed additions:
these alternatives failed predeclared earlier development precision gates.
Each omitted alternate-source proposal remains explicitly diagnostic, bounded
and not mislabeled as false. No score scaling, user manual verification,
quality-mode choice or deletion of originals.

Independent COCO holdout: untouched seed20270105, 20 exact image IDs and SHA256
from frozen selection `d3eac33dd037b6e31c4cf8686f2231ffca56d68e26f0fc429ba422365b2f9d18`.
Official annotation subset and exact 80-class mapping hash verified before
inference. For same actual shared-stage input, capture baseline localized rows
before selection; prove their valid raw localized outputs match archived prior
baseline on DEV sample and compare closed invariant each independent image.
Official COCO bbox AP (.50:.95), AP50/AP75/sizes, AR100, fixed .50/IoU .50 P/R
and all-emitted/IoU .50 P/R must not regress (closed signature exact; floating-point
rounding tolerance 1e-12 only for metric display). Outside-taxonomy predictions
are unscored by COCO, not assumed false. No prior holdout tuning.

Fresh independent real events: `fresh-event-annotations.json` SHA256
`53c0603a686ffa0d07ec67a6954ee943d262b2f3309c51675a5198ff6ba19cc7`, two new
licensed actual public photos, 12 selected targets (10 broad, 2 closed),
annotations and exact bytes fixed before inference. Candidate **raw emitted**
broad and total selected class-aware IoU≥.5 target coverage may not regress.
Closed controls invariant. Separate blinded single-reviewer raw sample: seed
20270106, up to 12 random localized emitted candidates per image/model; source
assignment hidden until frozen judgment, correct/incorrect/indeterminate rubric.
Candidate correct fraction and determinate precision may not regress, incorrect
fraction may not increase. Meaningful improvement if at least one additional
broad selected target OR at least a five-percentage-point reduction in sampled
incorrect fraction (with no correct-fraction regression). These finite diagnostics
are not claims of universal precision. No post-hoc retuning; failure means no PR.

Operational envelope: one actual local CPU process, two threads, target normal
COCO warm median ≤60 s and peak process RSS ≤8 GiB (absolute tested hardware
bounds, not a universal SLA); monitor disk, memory pressure and thermal status.
Actual shared-stage elapsed and measured extra-source stage seconds reported;
subtracting stage time is not an isolated baseline latency benchmark. Large
real photos may be slower and no real-time camera claims. Model manifests and
engine fingerprint rechecked unchanged after inference. If gate passes, full
regression + actual API/segmentation/region search tests required before PR.
