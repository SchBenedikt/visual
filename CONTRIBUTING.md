# Contributing

Run `pip install -e '.[inference,ann,dev]'`, `make check`; download only the
pinned models and run `VISUAL_TEST_MODELS=/path/to/models make inference`.
The lightweight deterministic provider fixture is not a substitute for the
separate real inference smoke test. All changes to pipeline semantics must
bump the fingerprint/taxonomy as appropriate. Preserve per-tenant boundaries,
generation fencing and user corrections. Benchmark both speed and quality;
never publish results without dataset, protocol, hardware and coverage.
Do not commit model weights, media, keys or databases.
