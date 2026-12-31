# Install, operate and backup

Native Linux CPU is the reference deployment. Debian/Ubuntu install FFmpeg,
Tesseract English/German and Python venv; use the commands in README. macOS
Homebrew packages `ffmpeg`, `tesseract`, `tesseract-lang` and Python 3.12
are appropriate; MPS is an unverified option. On ARM64 Linux wheels must match
architecture. CUDA can use a native CUDA-compatible PyTorch wheel and
`VISUAL_DEVICE=cuda`; CUDA, ROCm and MPS not validated here. Explicit unsupported
accelerators fail rather than silently misreporting CPU. Auto chooses CUDA/MPS/CPU.
The default Docker image targets CPU. An optional experimental CUDA image is described below; it does not change CPU builds or releases.

| Environment | Meaning |
|---|---|
| VISUAL_DATA_DIR | SQLite and restricted staging, default data |
| VISUAL_MODEL_DIR | downloaded model manifests and safetensors, default models |
| VISUAL_TOKENS_JSON | required mapping of tenant name to distinct ≥32-character secret |
| VISUAL_DEVICE | auto/cpu/cuda/mps |
| VISUAL_THREADS | PyTorch thread cap (4) |
| VISUAL_MAX_UPLOAD_BYTES | per file (64 MiB) |
| VISUAL_MAX_PIXELS | decoded pixel limit (50 million) |
| VISUAL_MAX_QUEUE / VISUAL_MAX_BATCH | 128 jobs, 16 uploads |
| VISUAL_MAX_FRAMES / VISUAL_MAX_VIDEO_SECONDS | at most 12 sampled frames, duration 3600s |
| VISUAL_OCR_LANGUAGES | eng+deu (install matching Tesseract packs) |

Run one worker process per data directory. On TrueNAS SCALE deploy the CPU
Compose equivalent/custom app with protected persistent volumes, user 10001
write access and an internal network. Do not mount the Nextcloud files directory.
No direct access to other tenants; configure HTTPS via existing reverse proxy
and request limits. Run `visual ensure-models` before native service start, then
`visual verify-models`. Compose runs a one-shot setup automatically; invalid
existing manifests fail setup and require explicit administrator repair. Offline use after installation works;
do not allow unnecessary egress in production.

For approximate search install the `ann` extra and run
`visual build-index --tenant local` on a stable library. New changes
invalidate snapshot use until rebuild; exact fallback keeps results correct.
Snapshot generations are immutable local trusted files. While service is stopped,
old ANN generation directories may be removed; keep the generation referred by
manifest.json if still current. Index rebuild requires free disk space and RAM.
This is experimental, not an automatic continuously updated ANN.

Backup `visual backup /protected/visual-backup.sqlite`; it captures a consistent
SQLite snapshot. For *resumable queued uploads*, stop the service and also copy
the spool directory (or finish all pending jobs first). Encrypt backups at rest.
Restore only to a new empty isolated data directory with service stopped and
verify `visual integrity`; paths in queued jobs refer to the original spool
path, so restore at the same path or do not restore a pending job database.
Regenerate FAISS snapshots; retain model manifest/revision for compatible
embeddings. Deleting a record does not securely erase old backups/WAL pages;
apply retention appropriate to your threat model.

Bulk index an explicitly selected local directory with bounded multipart
requests; use the same path for stable idempotent IDs:
```bash
export VISUAL_CLIENT_TOKEN="$TOKEN"
visual index /path/to/authorized/photos
visual stats
visual job JOB_ID
visual cancel JOB_ID
```
The directory traversal skips symlinks. The client only queues metadata
analysis; it never edits or deletes originals. Remote network clients must use
HTTPS, and credentials must belong to the correct access scope.

For exact Linux CPU dependencies from the development validation environment,
see `constraints-linux-cpu.txt` (includes development tools). Install the CPU
PyTorch wheel first, then use `pip install -c constraints-linux-cpu.txt -e
'.[inference,ann,dev]'`. Other architectures and CUDA require their own
validated constraints; do not install the Linux CPU-specific build on macOS.

## Optional NVIDIA CUDA container (experimental)

Use a Linux NVIDIA host with a driver compatible with CUDA 13.2, NVIDIA
Container Toolkit and Docker Compose 2.30 or later. This variant uses the
official [PyTorch CUDA 13.2 wheel index](https://download.pytorch.org/whl/cu132/)
and explicit `torch==2.16.0+cu132` and `torchvision==0.29.1+cu132`
pins. The official Torchvision wheel metadata declares Torch ≥ 2.14.0.
The CPU variant retains its existing locked versions. CUDA dependency
wheels are resolved from the official Torch metadata; this is not a
fully independently frozen GPU transitive lock.

After creating your local `.env` with strong unique tenant credentials:

```bash
docker compose -f docker-compose.web.yml -f docker-compose.cuda.yml up --build -d
docker compose -f docker-compose.web.yml -f docker-compose.cuda.yml exec visual \
  python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
```

The same override works with backend-only `docker-compose.yml`.
The backend service requests NVIDIA GPU access and explicitly sets
`VISUAL_DEVICE=cuda`; model setup remains CPU-only and uses the persistent
model cache. No new public ports, elevated capabilities, or Docker socket
mount are added. The read-only root filesystem and nonroot application user
are inherited from the base Compose file. Existing health checks test
liveness, not GPU recognition quality; verify readiness and run actual
inference tests with a representative dataset before production.

The opt-in `CUDA image build (experimental)` GitHub workflow builds the
image and checks imported wheel versions and Compose configuration. It
does not publish an image or claim a GPU inference benchmark. The CUDA
wheel availability and declared package dependencies were checked;
the GPU container build and CUDA inference have **not** been run on a
GPU-equipped host for this revision. Native MPS remains outside Docker.

## Face-aligned native layout

`scripts/setup.sh` (optionally `--base-only` for explicitly limited diagnostics),
`scripts/start.sh service`, `scripts/start.sh web`, `scripts/start.sh doctor`,
`make check` mirror the sister project's local workflow. Linux uses constrained
CPU dependencies; macOS uses native wheels. Full default weights occupy about
2.2 GiB plus tokenizer/config files, not counting the virtual environment or
model runtime memory. For remote deployment use a restricted TLS reverse proxy,
not direct unprotected ports. No model payload ships in Git or Docker layers.

### Reindex and tenant maintenance

For a previously indexed, explicitly authorized local directory, reuse the
same source directory and stable media IDs. Normal indexing is idempotent;
force reindex bypasses cache reuse and requires the same original bytes:

```bash
visual index /path/to/authorized/photos --force-reindex
```

The service never scans a filesystem on its own or downloads arbitrary
external sources. Originals are not kept after analysis, so bulk reindex
requires a client resubmission. Use the web Index management panel for
tenant-scoped preview cleanup, finished-job cleanup and typed-confirmation
reset. Keep independent backup copies before schema-5 migration or reset.
Existing stale ANN files and backups have separate administrator-managed
retention; logical deletion cannot guarantee physical erasure.
