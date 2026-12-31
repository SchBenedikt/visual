"""Measure category-index migration and optional ANN against an existing synthetic DB."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from scripts.benchmark_storage import latency
from visual_core.ann import Snapshot, build
from visual_core.store import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ann-dir", type=Path, required=True)
    parser.add_argument("--metadata-max", type=int, default=5_000_000)
    a = parser.parse_args()
    start = time.perf_counter()
    s = Store(a.db)
    migration = time.perf_counter() - start
    t = "benchmark"
    version = "synthetic-v1"
    with s.connect() as c:
        count = c.execute("SELECT count(*) FROM media WHERE tenant=?", (t,)).fetchone()[0]
        dim = c.execute(
            "SELECT length(embedding)/4 FROM media WHERE tenant=? AND embedding IS NOT NULL LIMIT 1",
            (t,),
        ).fetchone()[0]
    result = {
        "method": "same synthetic corpus as storage baseline, new transactional materialized category index; IVF SQ8 approximate candidates followed by exact cosine rerank",
        "initial_media": count,
        "dimension": dim,
        "migration_seconds": migration,
        "category_directory": latency(lambda _: s.categories(t, "object.", "", 20), 100),
        "category_page": latency(lambda _: s.by_category(t, "object.animal.dog", "", 50), 100),
    }
    print("category", result, flush=True)
    start = time.perf_counter()
    manifest = build(s, a.ann_dir, t, version, nlist=128, train_max=8192, nprobe=48)
    result["ann_build_seconds"] = time.perf_counter() - start
    result["ann_manifest"] = {
        k: v
        for k, v in manifest.items()
        if k not in ("tenant", "index_sha256", "mapping_sha256", "generation", "built")
    }
    result["ann_bytes"] = sum(p.stat().st_size for p in a.ann_dir.rglob("*") if p.is_file())
    snapshot = Snapshot(s, a.ann_dir)
    rng = np.random.default_rng(2027)
    queries = [rng.standard_normal(dim, dtype=np.float32) for _ in range(5)]
    start = time.perf_counter()
    cold = snapshot.search(t, version, queries[0], 20)
    result["ann_first_query_ms"] = (time.perf_counter() - start) * 1000
    assert cold is not None
    cover = []
    for q in queries:
        exact = s.search(t, q, version, 20)
        approx = snapshot.search(t, version, q, 20)
        cover.append(len(set(x["id"] for x in exact) & set(x["id"] for x in approx)) / 20)
    result["ann_recall_at_20_random_vectors"] = cover
    result["ann_warm"] = latency(
        lambda i: snapshot.search(t, version, queries[i % len(queries)], 20), 50
    )
    result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    a.output.write_text(json.dumps(result, indent=2))
    print("ann", result, flush=True)
    # Extend metadata only after the actual 1M-vector comparisons.
    start = time.perf_counter()
    for low in range(count, a.metadata_max, 5000):
        end = min(a.metadata_max, low + 5000)
        with s.connect(write=True) as c:
            c.executemany(
                """INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated,captured)
                 VALUES(?,?,?,?,?,'done',?,?)""",
                [
                    (t, f"{i:09}", f"h{i}", version, "gen", time.time(), "2026-01-01")
                    for i in range(low, end)
                ],
            )
            c.executemany(
                "INSERT INTO category_members VALUES(?,?,?,?)",
                [
                    (t, f"{i:09}", "object.animal.dog" if i % 2 else "object.vehicle.car", 0.9)
                    for i in range(low, end)
                ],
            )
    queries_ids = [f"{int(x):09}" for x in rng.integers(0, a.metadata_max, size=1000)]
    result["metadata_only_extension"] = {
        "media": a.metadata_max,
        "additional_metadata_only": a.metadata_max - count,
        "insert_seconds": time.perf_counter() - start,
        "lookup": latency(lambda i: s.get(t, queries_ids[i]), 100),
        "batch_1000": latency(lambda _: s.batch(t, queries_ids), 20),
        "category_page": latency(lambda _: s.by_category(t, "object.animal.dog", "", 50), 100),
        "category_directory": latency(lambda _: s.categories(t, "object.", "", 20), 100),
        "database_bytes": a.db.stat().st_size,
    }
    a.output.write_text(json.dumps(result, indent=2))
    print("metadata extension", result["metadata_only_extension"], flush=True)


if __name__ == "__main__":
    main()
