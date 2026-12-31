# Dense recognition: default evidence visibility

The default detail, category, live-camera and object-intelligence views no longer
exclude every independently uncorroborated primary detection. They include
independently supported or legacy detections and strong primary-model-only
predictions meeting the existing raw score convention (at least .75), with no
competing labels, crop-edge truncation or strong contradictory crop evidence.
The latter remain explicitly provisional, with dashed boxes and a distinct
label, not verified or calibrated. All lower-evidence hypotheses remain
accessible; category gallery retains every matching media card even if its boxes
are hidden by default. No user confirmation is needed to run recognition.

This policy was fixed before applying it to the previous 20-image official COCO
sample's archived actual raw predictions (not new inference or threshold
selection). At class-aware IoU .50, on all visible mapped detections:

| Overlay subset | TP | FP | FN | Precision | Recall | AP-small |
|---|---:|---:|---:|---:|---:|---:|
| Previous supported/legacy-only default | 56 | 7 | 83 | 88.89% | 40.29% | 16.20% |
| Supported + strong primary-only default | 85 | 15 | 54 | 85.00% | 61.15% | 34.46% |
| All raw indexed predictions | 100 | 59 | 39 | 62.89% | 71.94% | 42.20% |

29 additional already-detected true instances become visible by default, with
8 additional false boxes. This is a display-policy trade-off, not an algorithmic
recognition gain or a universal accuracy claim. Raw inference, stored rows,
model scores, and the original source-specialization results are unchanged.
Actual subset summaries: [dense-overlay-visibility.json](benchmarks/dense-overlay-visibility.json).
