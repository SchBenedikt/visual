"""Reproducible synthetic metadata/vector benchmark. Not an image inference test."""

import argparse
import json
import os
import platform
import resource
import tempfile
import time
from pathlib import Path

import numpy as np

from visual_core.store import Store, dumps


def latency(fn, n):
    values = []
    for i in range(n):
        start = time.perf_counter()
        fn(i)
        values.append((time.perf_counter() - start) * 1000)
    return {f"p{q}_ms": round(float(np.percentile(values, q)), 3) for q in (50, 95, 99)}


def run(directory, scales, dimension=768, vector_max=1_000_000, seed=2026):
    store = Store(directory / "synthetic.sqlite")
    rng = np.random.default_rng(seed)
    q = rng.normal(size=dimension).astype("float32")
    q /= np.linalg.norm(q)
    result = {
        "method": "synthetic SQLite metadata, normalized random vectors; no ML inference or actual photos",
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "seed": seed,
        "dimension": dimension,
        "vector_max": vector_max,
        "results": [],
    }
    old = 0
    prefix = "benchmark"
    version = "synthetic-v1"
    for scale in scales:
        start = time.perf_counter()
        for low in range(old, scale, 2000):
            end = min(scale, low + 2000)
            end - low
            nv = max(0, min(end, vector_max) - low)
            vectors = rng.standard_normal((nv, dimension), dtype=np.float32)
            if nv:
                vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            now = time.time()
            with store.connect(write=True) as c:
                c.executemany(
                    """INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated,captured,embedding_version,embedding)
                  VALUES(?,?,?,?,?,'done',?,?,?,?)""",
                    [
                        (
                            prefix,
                            f"{i:09}",
                            f"h{i}",
                            version,
                            "gen",
                            now,
                            "2026-01-01",
                            version if i < vector_max else None,
                            vectors[i - low].astype("<f4").tobytes() if i < vector_max else None,
                        )
                        for i in range(low, end)
                    ],
                )
                c.executemany(
                    "INSERT INTO predictions VALUES(?,?,?,?,?,?,?)",
                    [
                        (
                            prefix,
                            f"{i:09}",
                            0,
                            "object",
                            "object.animal.dog" if i % 2 else "object.vehicle.car",
                            0.9,
                            dumps(
                                {
                                    "kind": "object",
                                    "category": "object.animal.dog"
                                    if i % 2
                                    else "object.vehicle.car",
                                    "score": 0.9,
                                }
                            ),
                        )
                        for i in range(low, end)
                    ],
                )
        elapsed = time.perf_counter() - start
        old = scale
        with store.connect() as c:
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        queries = [f"{int(x):09}" for x in rng.integers(0, scale, size=1000)]
        indexed = latency(lambda i: store.get(prefix, queries[i]), 100)
        batch = latency(lambda _: store.batch(prefix, queries), 20)

        def legacy_category(_):
            with store.connect() as c:
                return c.execute(
                    "SELECT DISTINCT category FROM predictions p WHERE p.tenant=? AND p.category LIKE 'object.%' AND NOT EXISTS(SELECT 1 FROM corrections f WHERE f.tenant=p.tenant AND f.media_id=p.media_id AND f.category=p.category AND f.action='reject') UNION SELECT category FROM corrections WHERE tenant=? AND category LIKE 'object.%' AND action='confirm' ORDER BY category LIMIT 20",
                    (prefix, prefix),
                ).fetchall()

        category = latency(legacy_category, 10)
        num_vectors = min(scale, vector_max)
        # 5M metadata-only stage does not repeat 1M vector searches.
        semantic = (
            latency(lambda _: store.search(prefix, q, version, 20), 5)
            if scale <= vector_max
            else None
        )
        row = {
            "media": scale,
            "vectors": num_vectors,
            "insert_ms": round(elapsed * 1000, 3),
            "insert_rows_per_second": round(
                (scale - (result["results"][-1]["media"] if result["results"] else 0)) / elapsed, 2
            ),
            "lookup": indexed,
            "batch_1000": batch,
            "category_directory": category,
            "exact_search": semantic,
            "db_bytes": store.path.stat().st_size,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        result["results"].append(row)
        print(json.dumps(row), flush=True)
    with store.connect() as c:
        c.execute(
            "PRAGMA user_version=1"
        )  # intentionally emulate pre-index state for migration benchmark
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scales",
        nargs="+",
        type=int,
        default=[10000, 50000, 100000, 200000, 500000, 1000000, 5000000],
    )
    p.add_argument("--vector-max", type=int, default=1000000)
    p.add_argument("--dimension", type=int, default=768)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--directory", type=Path)
    a = p.parse_args()
    if a.directory:
        a.directory.mkdir(parents=True, exist_ok=True)
        result = run(a.directory, a.scales, a.dimension, a.vector_max)
    else:
        with tempfile.TemporaryDirectory() as d:
            result = run(Path(d), a.scales, a.dimension, a.vector_max)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
