# Second revision audit (baseline fa1006d)

The initial detector uses one global RT-DETR R50 pass with a 640-pixel processor.
Downscaling a distant object can remove useful detail. Previously accurate and
maximum profiles merely lowered object thresholds and applied semantic mirror
consistency; they did not increase localization resolution. Raw scores are
uncalibrated. The original store/API have tenant-safe queues, bounded exact search
and optional IVF-SQ8, but no general paginated media browsing or retained preview.
The initial 48-image COCO evaluation was diagnostic, not official mAP, and the
1M-vector sweep uses synthetic vectors.

This revision adds full-coverage native overlapping tiles, class-aware duplicate
suppression, explicit edge uncertainty, model selection, per-frame provenance
and inference timings; optional private JPEG previews and tenant-scoped listing;
a separate authenticated Streamlit application. Existing API clients retain
their response contract; new pipeline options change fingerprints. Optional
alternate runtimes and models must not be described as validated until measured.

Python 3.11 baseline CI included vulnerable runner setuptools 79.0.1
(GHSA-xmj3-9gf7-h52w); CI now upgrades setuptools to at least 84.1 before auditing.
