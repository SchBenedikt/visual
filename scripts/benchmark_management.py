"""Synthetic bulk management benchmark; never points at a real index."""

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

from visual_core.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.count <= 1000000:
        parser.error("Choose 1 to 1,000,000 synthetic rows")
    with tempfile.TemporaryDirectory(prefix="visual-management-") as directory:
        store = Store(Path(directory) / "synthetic.sqlite")
        now = time.time()
        started = time.perf_counter()
        with store.connect(write=True) as c:
            c.executemany(
                """INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated)
                         VALUES('demo',?,'synthetic','test','g','done',?)""",
                ((f"media-{i:08d}", now) for i in range(args.count)),
            )
            c.executemany(
                """INSERT INTO category_members VALUES('demo',?,'object.animal.dog',.9)""",
                ((f"media-{i:08d}",) for i in range(args.count)),
            )
            c.executemany(
                """INSERT INTO media_details(tenant,media_id,preview) VALUES('demo',?,?)""",
                ((f"media-{i:08d}", b"synthetic-preview") for i in range(0, args.count, 10)),
            )
            c.executemany(
                """INSERT INTO corrections VALUES('demo',?,'object.animal.dog','reject','{}')""",
                ((f"media-{i:08d}",) for i in range(0, args.count, 100)),
            )
            c.execute(
                """INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated)
                       VALUES('other','protected','synthetic','test','g','done',?)""",
                (now,),
            )
        seed = time.perf_counter() - started
        started = time.perf_counter()
        plan = store.reset_plan("demo")
        plan_seconds = time.perf_counter() - started
        started = time.perf_counter()
        result = store.reset("demo", plan["revision"], plan["plan_token"], "RESET INDEX")
        reset_seconds = time.perf_counter() - started
        assert (
            store.stats("demo")["media"] == {}
            and store.get("other", "protected")["state"] == "done"
        )
        with store.connect() as c:
            tombstones = c.execute(
                "SELECT count(*) FROM tenant_changes WHERE tenant='demo' AND action='delete'"
            ).fetchone()[0]
        assert tombstones == args.count and store.integrity() == ["ok"]
        report = {
            "protocol": "Synthetic SQLite metadata, category members, previews and corrections; no inference or actual photos. Other tenant preserved.",
            "platform": platform.platform(),
            "count": args.count,
            "seed_seconds": seed,
            "plan_seconds": plan_seconds,
            "reset_seconds": reset_seconds,
            "removed_media": result["media"],
            "removed_previews": result["previews"],
            "removed_corrections": result["corrections"],
            "tombstones": tombstones,
            "other_tenant_preserved": True,
            "integrity": "ok",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
