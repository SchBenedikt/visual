"""Measure speed/quality tradeoff on an already built synthetic snapshot."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from visual_core.ann import Snapshot
from visual_core.store import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--ann-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    store = Store(args.db)
    snapshot = Snapshot(store, args.ann_dir)
    rng = np.random.default_rng(2027)
    queries = [rng.standard_normal(768, dtype=np.float32) for _ in range(3)]
    references = [
        set(r["id"] for r in store.search("benchmark", q, "synthetic-v1", 20)) for q in queries
    ]
    assert snapshot.search("benchmark", "synthetic-v1", queries[0], 20) is not None
    data = []
    for nprobe in (48, 64, 96, 128):
        snapshot.cached[1].nprobe = nprobe
        latencies = []
        recalls = []
        for i in range(15):
            q = queries[i % len(queries)]
            start = time.perf_counter()
            result = snapshot.search("benchmark", "synthetic-v1", q, 20)
            latencies.append((time.perf_counter() - start) * 1000)
            recalls.append(len(references[i % len(queries)] & set(r["id"] for r in result)) / 20)
        row = {
            "nprobe": nprobe,
            "mean_recall_at_20": float(np.mean(recalls)),
            "p50_ms": float(np.percentile(latencies, 50)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
        }
        data.append(row)
        print(row, flush=True)
    args.output.write_text(
        json.dumps(
            {
                "protocol": "Three deterministic normalized random queries, exact reference over 1M 768-dimensional vectors, 15 warm trials per nprobe; not semantic quality.",
                "results": data,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
