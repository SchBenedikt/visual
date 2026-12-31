# macOS: FAISS and PyTorch process isolation

## Observed failure

On a native Apple Silicon Mac (Darwin 27.0.0, Python 3.12,
`faiss-cpu` 1.16.1 and PyTorch 2.16.0), importing both libraries alone
succeeded in both orders. That is not sufficient to establish runtime
compatibility. An isolated process performing FAISS IVF-SQ8 train/add/search
on 180 synthetic 16-dimensional float32 vectors and PyTorch four-thread
512×512 matrix multiplication failed in **both** orders with SIGABRT
(return code −6):

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

This is a native runtime collision, not a Python exception. Reordering imports
or catching an exception does not reliably prevent the crash. We do not set
`KMP_DUPLICATE_LIB_OK`, replace libraries, or change global configuration.

## Containment

On macOS, the ANN build and candidate retrieval run in a separate Python
process. The service never loads FAISS into its PyTorch process through
this ANN path. The parent validates the manifest, tenant, embedding version,
change cursor and checksums; only the trusted local index path and numerical
query are used by the search subprocess. Candidate IDs return over a local
JSON pipe, and are validated, mapped and exactly reranked against the
parent's tenant-scoped SQLite transaction. No remote index loading, pickle,
or shell is used. ANN search has a 30-second worker timeout; explicit index
build has a 900-second timeout. A missing, stale, malformed or failed worker
result falls back to the existing exact, bounded-memory search; the HTTP API
reports `mode: exact`. Build failures fail explicitly rather than publishing
a partial index.

On non-macOS platforms, the existing in-process, cached FAISS snapshot
path remains unchanged. The subprocess path adds startup, checksum and
index-loading overhead for each approximate search; for small libraries,
exact search may be faster. Large-library macOS subprocess throughput,
long-running concurrency and alternate native dependency builds are
not measured here. No claim is made that the conflicting native libraries
have been repaired or that combining them in a single process is safe.

## Verification

Run in the project environment:

```sh
python -m pytest -q tests/test_ann_platform.py \
  tests/test_core.py::test_ann_snapshot_isolation_and_stale_fallback --durations=5
```

Measured on the above Mac: **5 tests passed in 1.36 seconds**, including an
actual subprocess that executes Torch matrix multiplication, builds the
synthetic ANN index, retrieves five results with the same IDs and scores
(within floating-point tolerance) as exact search, rejects a different
tenant and a stale index, and executes Torch matrix multiplication again.
FAISS is absent from that parent process's imported modules. The real
native-runtime regression test took 0.93 seconds in that run; this is a
small synthetic test, not a production latency benchmark. Additional tests
simulate native worker failure and timeout and assert exact HTTP fallback.
The real native regression is skipped when macOS or either optional runtime
is unavailable. Other tests require no model downloads.
