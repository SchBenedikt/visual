# Product integration validation

This revision improves the local recognition application's operation,
evidence reporting and export paths, not the recognition algorithm itself.
No detector thresholds, model scores or inference outputs were changed.
The 96% Precision/Recall/F1 development goals remain unverified.

## Implemented

- Image analysis supports multiple files through the existing authenticated,
  bounded asynchronous batch API. Stable content/configuration IDs preserve
  compatible existing single-file behavior; duplicate inputs are identified,
  per-file/count/aggregate limits enforced, accepted and rejected items shown
  separately, and the selected job automatically updates without opening
  another workspace. Other accepted jobs continue on the backend.
- Media inspection includes original/annotated retained preview switching,
  scrollable bounded zoom, category and evidence filters, localized and
  distinct-category counts, recorded processing time, object crop and existing
  region-mask controls. Person-box visibility remains the existing explicit
  session preference; generic person rectangles never identify people.
- Actual OCR text, words, raw confidences and optional corroboration evidence
  are displayed. Unconfirmed OCR hypotheses, where supplied by the backend,
  are separate from indexed text. Scene/material/caption/relationship
  hypotheses continue to be clearly distinguished from localized objects.
- JSON and CSV metadata can be exported through tenant-authenticated
  attachments at `/api/v1/media/{id}/export?format=json|csv`. CSV protects
  formula-like textual cells and does not invent boxes for unlocalized rows.
  Authenticated web sessions can also export the annotated retained JPEG with
  their current filters via bounded inline downloads.
- OpenAPI documents existing tenant-bearer and additional administrator
  authentication; the pre-body authentication/rate/resource gate is unchanged.
- The evaluation dashboard presents actual archived independent paired COCO,
  selected-event and visibility-only data, with report scope, raw counts,
  precision/recall/F1/FDR, AP and size breakdown, performance data, provenance
  SHA-256, explicitly unmeasured metrics and unachieved development targets.
  A reproducible summary generator reads the existing source archives.
- Optional CUDA 13.2 Dockerfiles/Compose override and a manual build-only
  workflow prepare a separate NVIDIA path without altering the CPU image,
  broadening network ports or publishing a container. Official accelerator
  wheel availability and declared compatibility were inspected; this variant
  is experimental until built and actually tested with a compatible GPU.

## Actual verification

- Full cloud non-inference Python regression suite: **110 passed, 3 skipped,
  3 inference deselected**. Ruff and Python compileall passed. Model
  dependencies and weights were not downloaded for these product tests.
- Authenticated API integration tests exercise multi-upload admission,
  processing, cross-tenant denial, exact JSON metadata export, OCR/prediction
  CSV, invalid formats, cache-control and documented authorization schemes.
- Streamlit AppTest checks rendered measured metrics and OCR text. The
  separate browser smoke test uses a real frontend, real authenticated HTTP
  service and deterministic test-only engine. Chromium verified multi-image
  upload, two accepted items, selected completion/details, all three inline
  downloads (JSON/CSV/JPEG) and original preview switching. This fixture is
  synthetic and not a recognition-quality benchmark.
- A separate isolated actual demo backend with no fixture engine was used
  for the browser capture of the real measured-report page. The displayed
  results are the checked-in evaluation archives, not fresh simulated or
  generated detections. No private images were opened.

![Actual measured benchmark dashboard](assets/screenshots/product-benchmark.jpg)

The current archived closed-class subset contains 20 images and 139
annotated instances. At raw-score threshold 0.50 and IoU 0.50, the paired
candidate's mapped detections have 96 TP, 41 FP and 43 FN (70.1% precision,
69.1% recall, 69.6% F1; mAP@50:95 59.0%). This is not a measurement of
all open-world categories. The selected event comparison is 8/12 versus
9/12, not an exhaustive AP or recall measurement. The visible-overlay
comparison is an interface policy, not new model inference.

## Not verified or not implemented here

- Neither new detector inference quality nor arbitrary-open-world
  96% precision, recall and F1 is established by this product revision.
- Full original-resolution retention/zoom, continuous video tracking, face
  identity analysis, calibrated probabilities, general part segmentation,
  new semantic relationship models and production OCR accuracy are not
  claimed by these UI features.
- GPU hardware/driver operation, CUDA image build and actual GPU inference
  were not executed here: the isolated environment has no Docker daemon or
  compatible GPU. Run the new build-only workflow and separately validate
  CUDA inference before relying on that deployment. No GHCR release/image
  was published. Existing nonroot CPU Docker image and release CI remain
  unchanged.
