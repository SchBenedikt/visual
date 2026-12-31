"""Measure bounded keyset gallery queries over synthetic tenant data, not inference."""

import argparse
import io
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

from PIL import Image

from visual_core.store import Store, dumps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=200000)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 100 <= args.count <= 1000000 or not 1 <= args.repeats <= 100:
        parser.error("Choose 100–1,000,000 synthetic items and 1–100 repeats")
    with tempfile.TemporaryDirectory(prefix="visual-gallery-") as directory:
        store = Store(Path(directory) / "gallery.sqlite")
        out = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(out, "JPEG")
        preview = out.getvalue()
        category = "object.animal.dog"
        row = {
            "category": category,
            "kind": "object",
            "box": [0.1, 0.1, 0.4, 0.4],
            "score": 0.4,
            "uncertain": True,
            "score_type": "open_vocabulary_raw_score",
            "timestamp": None,
        }
        payload = dumps(row)
        started = time.perf_counter()
        matched = len(range(0, args.count, 4))
        with store.connect(write=True) as c:
            c.executemany(
                """INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated,frames)
                             VALUES('demo',?,'synthetic','test','g','done',0,'[null]')""",
                ((f"media-{i:08d}",) for i in range(args.count)),
            )
            c.executemany(
                """INSERT INTO media_details(tenant,media_id,preview) VALUES('demo',?,?)""",
                ((f"media-{i:08d}", preview) for i in range(0, args.count, 4)),
            )
            c.executemany(
                """INSERT INTO category_members VALUES('demo',?,? ,0.4)""",
                ((f"media-{i:08d}", category) for i in range(0, args.count, 4)),
            )
            c.executemany(
                """INSERT INTO predictions VALUES('demo',?,0,'object',?,0.4,?)""",
                ((f"media-{i:08d}", category, payload) for i in range(0, args.count, 4)),
            )
        seeded = time.perf_counter() - started
        timings = {}
        for name, cursor in [("first", ""), ("deep", f"media-{int(args.count * 0.9):08d}")]:
            times = []
            sizes = []
            for _ in range(args.repeats):
                started = time.perf_counter()
                page = store.gallery("demo", after=cursor, category=category)
                times.append((time.perf_counter() - started) * 1000)
                assert (
                    page["total"] == matched
                    and len(page["results"]) <= 12
                    and all(r["boxes"] for r in page["results"])
                )
                sizes.append(len(dumps(page).encode()))
            timings[name] = {
                "median_ms": statistics.median(times),
                "p95_ms": sorted(times)[int(0.95 * (len(times) - 1))],
                "min_ms": min(times),
                "max_ms": max(times),
                "response_bytes": max(sizes),
            }
        with store.connect() as c:
            plan = [
                r["detail"]
                for r in c.execute(
                    """EXPLAIN QUERY PLAN SELECT media_id FROM category_members
                    WHERE tenant=? AND category=? AND media_id>? ORDER BY media_id LIMIT 13""",
                    ("demo", category, ""),
                )
            ]
            assert any("SEARCH" in x and "tenant=?" in x for x in plan)
        result = {
            "protocol": "Synthetic SQLite metadata, 64x64 JPEG previews and one selected box per matching record; local store query plus base64 encoding, not HTTP/network/browser rendering.",
            "platform": platform.platform(),
            "media": args.count,
            "matching": matched,
            "page_max": 12,
            "repeats": args.repeats,
            "seed_seconds": seeded,
            "query_plan": plan,
            "timings": timings,
            "thumbnail_bytes": len(preview),
        }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
