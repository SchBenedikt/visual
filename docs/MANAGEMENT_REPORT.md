# Index management and live processing verification

Baseline: `32517a5e0135cb0d9e7fb2f35441f0fee853a4af`. Tested December 31,
2026 on an isolated local checkout and synthetic tenant databases. No
production media, models, accounts or external originals were changed. This
revision preserves the automatic recognition algorithm, model revisions,
category vocabulary and semantic embeddings.

## Management and migration

Schema 5 adds generation-fenced job progress, tenant reset epochs and a
retired staging-source queue. It preserves the existing media, predictions,
corrections, embeddings, exclusions and sync cursor on migration from schema 4.
Back up the original data directory, including pending spool, before upgrading;
previous binaries will reject the new schema.

- Selected-media deletion validates 1–100 unique IDs and commits all or
  nothing; cross-tenant/missing media produce 404 without partial deletion.
- Clear retained previews only, keeping predictions and corrections, or
  clear terminal jobs whose staging paths are no longer active.
- Reset plan shows media, previews, corrections/history, exclusions and job
  counts. Exact typed confirmation and a tenant/revision/epoch/count-bound
  token are checked again transactionally. The reset is tenant-only, preserves
  exclusions unless explicitly requested, and emits contiguous delete
  tombstones. Active work loses its generation; late completion cannot publish.
  Requests admitted before deletion/reset likewise cannot recreate the index
  after uploading. Internal retired paths are drained by the single worker.
- Force reindex bypasses cache reuse but requires identical original bytes for
  an existing stable ID. Corrections persist. No original reconstruction or
  hidden filesystem scanning; re-upload or resubmit via the CLI. This is
  logical deletion, not secure erase of stale snapshots, backups or WAL.

## Measured synthetic reset

A reproducible [benchmark script](../scripts/benchmark_management.py) created
100,000 synthetic media records, 100,000 category members, 10,000 synthetic
preview values, 1,000 corrections and a protected second tenant in a temporary
SQLite database. The actual Mac ARM64 run measured:

| Metric | Observed |
| --- | ---: |
| Synthetic seed | 2.090 s |
| Reset plan | 0.004 s |
| Transactional reset | 1.417 s |
| Removed media / generated delete events | 100,000 / 100,000 |
| Removed previews / corrections | 10,000 / 1,000 |
| Other tenant | Preserved |
| SQLite integrity check | OK |

[Raw benchmark JSON](benchmarks/management-reset-synthetic.json). This is
metadata throughput, not analysis or real-media throughput; real large
previews, FTS data, correction history and hardware can change results.

## Browser and model validation

- Actual browser analyzed the existing public synthetic park image and
  automatically displayed annotated results on the **same analysis tab** without
  clicking Refresh or navigating away. Live stage cards rendered during
  processing. A separate actual API test verified completed frames and detector
  passes matched the processed frame's reported pass count. Progress updates
  are actual backend milestones; they are not estimated completion times.
- Explicit Start, Capture, Recognize and Stop were tested with Chromium's
  synthetic fake-camera device using a locally generated Y4M video of the
  existing public demo image. A captured 960 × 640 frame produced
  **30 localized candidates in 22.32 seconds** in the real automatic CPU
  pipeline (one observed browser request; not accuracy or FPS). Stop removed
  the camera widget and displayed result. No physical camera, private photo or
  external camera service was used. The result is a manual sampled snapshot,
  not continuous realtime AI tracking.
- Actual browser displayed the reset affected counts, and verified the reset
  button was disabled until typed confirmation. No destructive operation
  against a user index occurred.
- Four genuine captures in [web documentation](WEB.md): live processing,
  automatic result, fake-camera recognition and reset-plan confirmation.
  Candidate boxes, including any false positives, are actual model outputs.
- **58 non-inference tests passed, one skipped** (optional local fixture/tool);
  three actual pinned-model inference, API search and ephemeral-live tests
  passed in a separate process. The real queue test was repeated after adding
  per-detector-pass progress and passed, checking the recorded count against
  actual per-frame metadata. The known macOS FAISS/PyTorch native import-order
  limitation remains documented in the previous report. Ruff and git checks
  passed.

Docker CLI is not installed on this local Mac. Docker build and Linux CI
remain to be checked by the repository's existing pipeline; no container
publication or production deployment was performed. Continuous automatic
camera capture, physical webcam testing, GPU performance and million-file
real-world maintenance were not measured or implemented here.
