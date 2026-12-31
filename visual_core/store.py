"""SQLite is authoritative. Foreign keys, tenant-prefixed indexes and fenced job commits."""

import heapq
import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .engine import unit

SCHEMA = """
CREATE TABLE IF NOT EXISTS media(
 tenant TEXT NOT NULL, id TEXT NOT NULL, hash TEXT NOT NULL, pipeline TEXT NOT NULL,
 generation TEXT NOT NULL, state TEXT NOT NULL, updated REAL NOT NULL,
 captured TEXT, frames TEXT, ocr TEXT, embedding_version TEXT, embedding BLOB,
 PRIMARY KEY (tenant,id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS media_cache ON media(tenant,hash,pipeline,state);
CREATE INDEX IF NOT EXISTS media_embeddings ON media(tenant,embedding_version,state);
CREATE TABLE IF NOT EXISTS predictions(
 tenant TEXT NOT NULL, media_id TEXT NOT NULL, seq INTEGER NOT NULL,
 kind TEXT NOT NULL, category TEXT NOT NULL, score REAL NOT NULL, payload TEXT NOT NULL,
 PRIMARY KEY(tenant,media_id,seq),
 FOREIGN KEY (tenant,media_id) REFERENCES media(tenant,id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS predictions_category ON predictions(tenant,category,media_id,score);
CREATE TABLE IF NOT EXISTS corrections(
 tenant TEXT NOT NULL, media_id TEXT NOT NULL, category TEXT NOT NULL, action TEXT NOT NULL,
 payload TEXT NOT NULL, PRIMARY KEY(tenant,media_id,category),
 FOREIGN KEY(tenant,media_id) REFERENCES media(tenant,id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS corrections_category ON corrections(tenant,category,action,media_id);
CREATE TABLE IF NOT EXISTS category_members(
 tenant TEXT NOT NULL,media_id TEXT NOT NULL,category TEXT NOT NULL,score REAL NOT NULL,
 PRIMARY KEY(tenant,media_id,category),
 FOREIGN KEY(tenant,media_id) REFERENCES media(tenant,id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS category_members_lookup ON category_members(tenant,category,media_id,score);
CREATE TABLE IF NOT EXISTS category_counts(
 tenant TEXT NOT NULL, category TEXT NOT NULL, count INTEGER NOT NULL,
 PRIMARY KEY(tenant,category)
) WITHOUT ROWID;
CREATE TRIGGER IF NOT EXISTS category_insert AFTER INSERT ON category_members BEGIN
 INSERT INTO category_counts VALUES(NEW.tenant,NEW.category,1)
 ON CONFLICT(tenant,category) DO UPDATE SET count=count+1;
END;
CREATE TRIGGER IF NOT EXISTS category_delete AFTER DELETE ON category_members BEGIN
 UPDATE category_counts SET count=count-1 WHERE tenant=OLD.tenant AND category=OLD.category;
 DELETE FROM category_counts WHERE tenant=OLD.tenant AND category=OLD.category AND count<=0;
END;
CREATE TABLE IF NOT EXISTS exclusions(tenant TEXT NOT NULL,id TEXT NOT NULL,PRIMARY KEY(tenant,id)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, tenant TEXT NOT NULL, media_id TEXT NOT NULL, generation TEXT NOT NULL,
 state TEXT NOT NULL, path TEXT, suffix TEXT NOT NULL, options TEXT NOT NULL,
 created REAL NOT NULL, updated REAL NOT NULL, priority INTEGER NOT NULL,
 attempts INTEGER NOT NULL DEFAULT 0, error TEXT, ready_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(state,priority DESC,ready_at,created);
CREATE INDEX IF NOT EXISTS jobs_media ON jobs(tenant,media_id,state);
CREATE INDEX IF NOT EXISTS jobs_tenant ON jobs(tenant,created,id);
CREATE TABLE IF NOT EXISTS changes(
 seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, media_id TEXT NOT NULL,
 action TEXT NOT NULL, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS tenant_change_seq(tenant TEXT PRIMARY KEY,seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS tenant_changes(tenant TEXT NOT NULL,seq INTEGER NOT NULL,media_id TEXT NOT NULL,action TEXT NOT NULL,updated REAL NOT NULL,PRIMARY KEY(tenant,seq)) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS changes_tenant ON changes(tenant,seq);
CREATE TABLE IF NOT EXISTS keyword_doc(docid INTEGER PRIMARY KEY,tenant TEXT NOT NULL,media_id TEXT NOT NULL,UNIQUE(tenant,media_id));
CREATE VIRTUAL TABLE IF NOT EXISTS keyword USING fts5(tenant UNINDEXED, media_id UNINDEXED, text);
CREATE TABLE IF NOT EXISTS metrics(key TEXT PRIMARY KEY, value REAL NOT NULL);
CREATE INDEX IF NOT EXISTS media_state ON media(tenant,state,id);
CREATE INDEX IF NOT EXISTS jobs_state_tenant ON jobs(tenant,state);
CREATE TABLE IF NOT EXISTS media_details(
 tenant TEXT NOT NULL, media_id TEXT NOT NULL, display_name TEXT NOT NULL DEFAULT '',
 suffix TEXT NOT NULL DEFAULT '', profile TEXT, analysis TEXT, preview BLOB,
 duration REAL, PRIMARY KEY(tenant,media_id),
 FOREIGN KEY(tenant,media_id) REFERENCES media(tenant,id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS correction_history(
 tenant TEXT NOT NULL, media_id TEXT NOT NULL, seq INTEGER PRIMARY KEY AUTOINCREMENT,
 category TEXT NOT NULL, action TEXT NOT NULL, payload TEXT NOT NULL, updated REAL NOT NULL,
 FOREIGN KEY(tenant,media_id) REFERENCES media(tenant,id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS correction_history_lookup ON correction_history(tenant,media_id,seq);

"""


class QueueFull(Exception):
    pass


class Missing(Exception):
    pass


class Conflict(Exception):
    pass


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def valid_id(id):
    if not isinstance(id, str) or not re.fullmatch(r"[A-Za-z0-9._:@-]{1,160}", id):
        raise ValueError("Invalid media identifier")
    return id


def words(value):
    return " ".join(re.findall(r"[^\W_]+", value.casefold(), flags=re.UNICODE)[:32])


def match_expression(value):
    return " AND ".join('"' + w + '"' for w in words(value).split())


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            version = c.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2, 3, 4):
                raise RuntimeError("Unsupported database schema")
            c.executescript(SCHEMA)
            if version == 1:
                c.execute("BEGIN IMMEDIATE")
                c.execute("""INSERT OR IGNORE INTO category_members
                    SELECT p.tenant,p.media_id,p.category,max(p.score) FROM predictions p
                    WHERE NOT EXISTS(SELECT 1 FROM corrections f WHERE f.tenant=p.tenant
                    AND f.media_id=p.media_id AND f.category=p.category AND f.action='reject')
                    GROUP BY p.tenant,p.media_id,p.category""")
                c.execute("""INSERT INTO category_members SELECT tenant,media_id,category,1 FROM corrections
                    WHERE action='confirm' ON CONFLICT(tenant,media_id,category) DO UPDATE SET score=1""")
                c.execute("PRAGMA user_version=2")
                c.commit()
            if version < 3:
                c.execute("BEGIN IMMEDIATE")
                c.execute("""INSERT OR IGNORE INTO tenant_changes SELECT tenant,
                   row_number() OVER(PARTITION BY tenant ORDER BY seq),media_id,action,updated FROM changes""")
                c.execute("""INSERT INTO tenant_change_seq SELECT tenant,max(seq) FROM tenant_changes GROUP BY tenant
                   ON CONFLICT(tenant) DO UPDATE SET seq=max(tenant_change_seq.seq,excluded.seq)""")
                c.execute("PRAGMA user_version=3")
                c.commit()
            if version < 4:
                c.execute("PRAGMA user_version=4")

    @contextmanager
    def connect(self, write=False):
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=30000")
        try:
            if write:
                c.execute("BEGIN IMMEDIATE")
            yield c
            if write:
                c.commit()
        except BaseException:
            if write:
                c.rollback()
            raise
        finally:
            c.close()

    def change(self, c, tenant, id, action):
        seq = c.execute(
            """INSERT INTO tenant_change_seq VALUES(?,1)
              ON CONFLICT(tenant) DO UPDATE SET seq=seq+1 RETURNING seq""",
            (tenant,),
        ).fetchone()[0]
        c.execute(
            "INSERT INTO tenant_changes VALUES(?,?,?,?,?)", (tenant, seq, id, action, time.time())
        )

    def metric(self, c, key, n=1):
        c.execute(
            "INSERT INTO metrics(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=value+excluded.value",
            (key, n),
        )

    def submit(
        self,
        tenant,
        id,
        file,
        hash,
        pipeline,
        options,
        suffix,
        max_queue,
        priority=0,
        captured=None,
        display_name="",
    ):
        valid_id(id)
        now = time.time()
        job = uuid.uuid4().hex
        generation = uuid.uuid4().hex
        with self.connect(write=True) as c:
            if c.execute(
                "SELECT 1 FROM exclusions WHERE tenant=? AND id=?", (tenant, id)
            ).fetchone():
                return {
                    "media_id": id,
                    "job_id": None,
                    "state": "excluded",
                    "reused": True,
                    "consumed": False,
                }
            existing = c.execute(
                "SELECT state,hash,pipeline,captured FROM media WHERE tenant=? AND id=?",
                (tenant, id),
            ).fetchone()
            if existing and existing["hash"] == hash and existing["pipeline"] == pipeline:
                if existing["state"] in ("done", "pending", "running"):
                    if captured is not None and captured != existing["captured"]:
                        c.execute(
                            "UPDATE media SET captured=?,updated=? WHERE tenant=? AND id=?",
                            (captured, now, tenant, id),
                        )
                        self.change(c, tenant, id, "upsert")
                    active = c.execute(
                        "SELECT id,state FROM jobs WHERE tenant=? AND media_id=? AND state IN ('queued','running')",
                        (tenant, id),
                    ).fetchone()
                    return {
                        "media_id": id,
                        "job_id": active["id"] if active else None,
                        "state": existing["state"],
                        "reused": True,
                        "consumed": False,
                    }
            if (
                c.execute(
                    "SELECT count(*) FROM jobs WHERE state IN ('queued','running')"
                ).fetchone()[0]
                >= max_queue
            ):
                raise QueueFull()
            # Cancel queued or running work; stale workers cannot publish their outputs.
            c.execute(
                "UPDATE jobs SET state='cancelled',updated=? WHERE tenant=? AND media_id=? AND state IN ('queued','running')",
                (now, tenant, id),
            )
            c.execute("DELETE FROM predictions WHERE tenant=? AND media_id=?", (tenant, id))
            c.execute("DELETE FROM category_members WHERE tenant=? AND media_id=?", (tenant, id))
            self._clear_keywords(c, tenant, id)
            c.execute(
                """INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated,captured)
              VALUES(?,?,?,?,?,'pending',?,?) ON CONFLICT(tenant,id) DO UPDATE SET hash=excluded.hash,
              pipeline=excluded.pipeline,generation=excluded.generation,state='pending',updated=excluded.updated,
              captured=excluded.captured,frames=NULL,ocr=NULL,embedding_version=NULL,embedding=NULL""",
                (tenant, id, hash, pipeline, generation, now, captured),
            )
            c.execute(
                """INSERT INTO media_details(tenant,media_id,display_name,suffix,profile)
                VALUES(?,?,?,?,?) ON CONFLICT(tenant,media_id) DO UPDATE SET
                display_name=excluded.display_name,suffix=excluded.suffix,profile=excluded.profile,
                analysis=NULL,preview=NULL,duration=NULL""",
                (tenant, id, display_name, suffix, options.get("profile")),
            )
            cached = c.execute(
                """SELECT id,frames,ocr,embedding_version,embedding FROM media
               WHERE tenant=? AND hash=? AND pipeline=? AND state='done' AND id!=? LIMIT 1""",
                (tenant, hash, pipeline, id),
            ).fetchone()
            if cached:
                c.execute(
                    """UPDATE media SET state='done',frames=?,ocr=?,embedding_version=?,embedding=?
                    WHERE tenant=? AND id=?""",
                    (
                        cached["frames"],
                        cached["ocr"],
                        cached["embedding_version"],
                        cached["embedding"],
                        tenant,
                        id,
                    ),
                )
                c.execute(
                    """INSERT INTO predictions SELECT tenant,?,seq,kind,category,score,payload
                    FROM predictions WHERE tenant=? AND media_id=?""",
                    (id, tenant, cached["id"]),
                )
                c.execute(
                    """UPDATE media_details SET (analysis,preview,duration)=
                    (SELECT analysis,preview,duration FROM media_details WHERE tenant=? AND media_id=?)
                    WHERE tenant=? AND media_id=?""",
                    (tenant, cached["id"], tenant, id),
                )
                self._refresh_keywords(c, tenant, id)
                self.metric(c, "cache_hits")
                self.change(c, tenant, id, "upsert")
                return {
                    "media_id": id,
                    "job_id": None,
                    "state": "done",
                    "reused": True,
                    "consumed": False,
                }
            c.execute(
                """INSERT INTO jobs(id,tenant,media_id,generation,state,path,suffix,options,created,updated,priority,ready_at)
                VALUES(?,?,?,?,'queued',?,?,?,?,?,?,?)""",
                (
                    job,
                    tenant,
                    id,
                    generation,
                    str(file),
                    suffix,
                    dumps(options),
                    now,
                    now,
                    priority,
                    now,
                ),
            )
            self.change(c, tenant, id, "upsert")
            return {
                "media_id": id,
                "job_id": job,
                "state": "queued",
                "reused": False,
                "consumed": True,
            }

    def recover(self):
        with self.connect(write=True) as c:
            c.execute(
                "UPDATE jobs SET state='queued',updated=? WHERE state='running'", (time.time(),)
            )
            c.execute("UPDATE media SET state='pending' WHERE state='running'")
            # Work that was superseded stays cancelled; callers never reanimate it.

    def claim(self):
        now = time.time()
        with self.connect(write=True) as c:
            row = c.execute(
                """SELECT * FROM jobs WHERE state='queued' AND ready_at<=?
              ORDER BY priority DESC,ready_at,created LIMIT 1""",
                (now,),
            ).fetchone()
            if not row:
                return None
            c.execute(
                "UPDATE jobs SET state='running',attempts=attempts+1,updated=? WHERE id=?",
                (now, row["id"]),
            )
            c.execute(
                "UPDATE media SET state='running',updated=? WHERE tenant=? AND id=? AND generation=?",
                (now, row["tenant"], row["media_id"], row["generation"]),
            )
            return dict(row, attempts=row["attempts"] + 1, state="running")

    def complete(self, job, result, elapsed):
        now = time.time()
        with self.connect(write=True) as c:
            if not self._current(c, job):
                return False
            t, id = job["tenant"], job["media_id"]
            predictions = result["predictions"]
            c.execute("DELETE FROM predictions WHERE tenant=? AND media_id=?", (t, id))
            c.executemany(
                "INSERT INTO predictions VALUES(?,?,?,?,?,?,?)",
                [
                    (t, id, i, r["kind"], r["category"], r["score"], dumps(r))
                    for i, r in enumerate(predictions)
                ],
            )
            blob = (
                unit(result["embedding"]).astype("<f4").tobytes()
                if result["embedding"] is not None
                else None
            )
            c.execute(
                """UPDATE media SET state='done',updated=?,frames=?,ocr=?,embedding_version=?,embedding=?
              WHERE tenant=? AND id=? AND generation=?""",
                (
                    now,
                    dumps(result["frames"]),
                    dumps(result["ocr"]),
                    result["embedding_version"],
                    blob,
                    t,
                    id,
                    job["generation"],
                ),
            )
            preview = result.get("preview")
            if preview is not None and (
                not isinstance(preview, bytes) or len(preview) > 256 * 1024
            ):
                raise ValueError("Invalid preview")
            c.execute(
                """UPDATE media_details SET analysis=?,preview=?,duration=? WHERE tenant=? AND media_id=?""",
                (dumps(result.get("analysis") or {}), preview, elapsed, t, id),
            )
            self._refresh_keywords(c, t, id)
            c.execute(
                "UPDATE jobs SET state='done',path=NULL,updated=? WHERE id=?", (now, job["id"])
            )
            self.change(c, t, id, "upsert")
            self.metric(c, "completed")
            self.metric(c, "inference_seconds", elapsed)
            return True

    def _current(self, c, job):
        r = c.execute(
            """SELECT 1 FROM jobs j JOIN media m ON m.tenant=j.tenant AND m.id=j.media_id
             WHERE j.id=? AND j.state='running' AND m.generation=j.generation""",
            (job["id"],),
        ).fetchone()
        return r is not None

    def fail(self, job, message, max_attempts):
        now = time.time()
        with self.connect(write=True) as c:
            if not self._current(c, job):
                return False
            retry = job["attempts"] < max_attempts
            c.execute(
                "UPDATE jobs SET state=?,error=?,ready_at=?,updated=?,path=CASE WHEN ? THEN path ELSE NULL END WHERE id=?",
                (
                    "queued" if retry else "failed",
                    message,
                    now + min(60, 2 ** job["attempts"]),
                    now,
                    retry,
                    job["id"],
                ),
            )
            c.execute(
                "UPDATE media SET state=?,updated=? WHERE tenant=? AND id=? AND generation=?",
                (
                    "pending" if retry else "failed",
                    now,
                    job["tenant"],
                    job["media_id"],
                    job["generation"],
                ),
            )
            self.change(c, job["tenant"], job["media_id"], "upsert")
            if not retry:
                self.metric(c, "failed")
            return retry

    def cleanup_candidates(self):
        with self.connect() as c:
            return [
                (r["id"], r["path"])
                for r in c.execute(
                    "SELECT id,path FROM jobs WHERE state='cancelled' AND path IS NOT NULL LIMIT 128"
                )
            ]

    def clear_path(self, id):
        with self.connect(write=True) as c:
            c.execute("UPDATE jobs SET path=NULL WHERE id=? AND state='cancelled'", (id,))

    def cancel(self, tenant, job_id):
        with self.connect(write=True) as c:
            r = c.execute("SELECT * FROM jobs WHERE tenant=? AND id=?", (tenant, job_id)).fetchone()
            if not r:
                raise Missing()
            if r["state"] in ("queued", "running"):
                now = time.time()
                c.execute("UPDATE jobs SET state='cancelled',updated=? WHERE id=?", (now, job_id))
                c.execute(
                    "UPDATE media SET state='cancelled',updated=? WHERE tenant=? AND id=? AND generation=?",
                    (now, tenant, r["media_id"], r["generation"]),
                )
                self.change(c, tenant, r["media_id"], "upsert")
                return "cancelled"
            return r["state"]

    def delete(self, tenant, id):
        with self.connect(write=True) as c:
            if not c.execute("DELETE FROM media WHERE tenant=? AND id=?", (tenant, id)).rowcount:
                raise Missing()
            c.execute("DELETE FROM exclusions WHERE tenant=? AND id=?", (tenant, id))
            c.execute(
                "DELETE FROM jobs WHERE tenant=? AND media_id=? AND state IN ('done','failed')",
                (tenant, id),
            )
            self._clear_keywords(c, tenant, id)
            c.execute(
                "UPDATE jobs SET state='cancelled',updated=? WHERE tenant=? AND media_id=? AND state IN ('queued','running')",
                (time.time(), tenant, id),
            )
            self.change(c, tenant, id, "delete")

    def exclude(self, tenant, id, excluded):
        valid_id(id)
        with self.connect(write=True) as c:
            if excluded:
                now = time.time()
                c.execute("INSERT OR IGNORE INTO exclusions VALUES(?,?)", (tenant, id))
                c.execute(
                    "UPDATE jobs SET state='cancelled',updated=? WHERE tenant=? AND media_id=? AND state IN ('queued','running')",
                    (now, tenant, id),
                )
                c.execute("DELETE FROM media WHERE tenant=? AND id=?", (tenant, id))
                self._clear_keywords(c, tenant, id)
                self.change(c, tenant, id, "delete")
            else:
                c.execute("DELETE FROM exclusions WHERE tenant=? AND id=?", (tenant, id))

    def _clear_keywords(self, c, tenant, id):
        row = c.execute(
            "SELECT docid FROM keyword_doc WHERE tenant=? AND media_id=?", (tenant, id)
        ).fetchone()
        if row:
            c.execute("DELETE FROM keyword WHERE rowid=?", (row[0],))
            c.execute("DELETE FROM keyword_doc WHERE docid=?", (row[0],))

    def _refresh_keywords(self, c, tenant, id):
        self._clear_keywords(c, tenant, id)
        row = c.execute(
            "SELECT ocr,state FROM media WHERE tenant=? AND id=?", (tenant, id)
        ).fetchone()
        c.execute("DELETE FROM category_members WHERE tenant=? AND media_id=?", (tenant, id))
        if not row or row["state"] != "done":
            return
        c.execute(
            """INSERT INTO category_members
             SELECT p.tenant,p.media_id,p.category,max(p.score) FROM predictions p WHERE p.tenant=? AND p.media_id=?
             AND NOT EXISTS(SELECT 1 FROM corrections f WHERE f.tenant=p.tenant AND f.media_id=p.media_id
             AND f.category=p.category AND f.action='reject') GROUP BY p.tenant,p.media_id,p.category""",
            (tenant, id),
        )
        c.execute(
            """INSERT INTO category_members SELECT tenant,media_id,category,1 FROM corrections
              WHERE tenant=? AND media_id=? AND action='confirm'
              ON CONFLICT(tenant,media_id,category) DO UPDATE SET score=1""",
            (tenant, id),
        )
        cats = [
            r[0]
            for r in c.execute(
                """SELECT DISTINCT p.category FROM predictions p WHERE p.tenant=? AND p.media_id=?
           AND NOT EXISTS(SELECT 1 FROM corrections f WHERE f.tenant=p.tenant AND f.media_id=p.media_id AND f.category=p.category AND f.action='reject')
           UNION SELECT category FROM corrections WHERE tenant=? AND media_id=? AND action='confirm'""",
                (tenant, id, tenant, id),
            )
        ]
        from .taxonomy import CATEGORIES

        labels = " ".join(
            " ".join([v, CATEGORIES.get(v, {}).get("en", ""), CATEGORIES.get(v, {}).get("de", "")])
            for v in cats
        )
        ocr = " ".join(v["text"] for v in json.loads(row["ocr"] or "[]"))
        docid = c.execute(
            "INSERT INTO keyword_doc(tenant,media_id) VALUES(?,?)", (tenant, id)
        ).lastrowid
        c.execute(
            "INSERT INTO keyword(rowid,tenant,media_id,text) VALUES(?,?,?,?)",
            (docid, tenant, id, labels + " " + ocr),
        )

    def correct(self, tenant, id, category, action, payload):
        with self.connect(write=True) as c:
            if not c.execute(
                "SELECT 1 FROM media WHERE tenant=? AND id=?", (tenant, id)
            ).fetchone():
                raise Missing()
            c.execute(
                """INSERT INTO corrections VALUES(?,?,?,?,?) ON CONFLICT(tenant,media_id,category)
               DO UPDATE SET action=excluded.action,payload=excluded.payload""",
                (tenant, id, category, action, dumps(payload)),
            )
            c.execute(
                """INSERT INTO correction_history(tenant,media_id,category,action,payload,updated)
                VALUES(?,?,?,?,?,?)""",
                (tenant, id, category, action, dumps(payload), time.time()),
            )
            self._refresh_keywords(c, tenant, id)
            c.execute(
                "UPDATE media SET updated=? WHERE tenant=? AND id=?", (time.time(), tenant, id)
            )
            self.change(c, tenant, id, "upsert")

    def get(self, tenant, id):
        with self.connect() as c:
            c.execute("BEGIN")
            row = c.execute(
                """SELECT id,hash,pipeline,state,updated,captured,frames,ocr,embedding_version
              FROM media WHERE tenant=? AND id=?""",
                (tenant, id),
            ).fetchone()
            if not row:
                raise Missing()
            out = dict(row)
            detail = c.execute(
                """SELECT display_name,suffix,profile,analysis,duration,preview IS NOT NULL AS has_preview
                FROM media_details WHERE tenant=? AND media_id=?""",
                (tenant, id),
            ).fetchone()
            if detail:
                out.update(dict(detail))
                out["analysis"] = json.loads(out["analysis"] or "{}")
                out["has_preview"] = bool(out["has_preview"])
            out["predictions"] = [
                json.loads(r[0])
                for r in c.execute(
                    """SELECT payload FROM predictions p
               WHERE tenant=? AND media_id=? AND NOT EXISTS(SELECT 1 FROM corrections f WHERE f.tenant=p.tenant
               AND f.media_id=p.media_id AND f.category=p.category AND f.action='reject') ORDER BY seq""",
                    (tenant, id),
                )
            ]
            out["corrections"] = [
                dict(category=r[0], action=r[1], **json.loads(r[2]))
                for r in c.execute(
                    "SELECT category,action,payload FROM corrections WHERE tenant=? AND media_id=?",
                    (tenant, id),
                )
            ]
            out["frames"] = json.loads(out["frames"] or "[]")
            out["ocr"] = json.loads(out["ocr"] or "[]")
            return out

    def batch(self, tenant, ids):
        out = {}
        with self.connect() as c:
            c.execute("BEGIN")
            for i in range(0, len(ids), 500):
                batch = ids[i : i + 500]
                params = ",".join("?" * len(batch))
                for row in c.execute(
                    f"""SELECT id,hash,pipeline,state,updated,captured,embedding_version
                    FROM media WHERE tenant=? AND id IN ({params})""",
                    (tenant, *batch),
                ):
                    out[row["id"]] = dict(row)
        return [out.get(id) for id in ids]

    def vector(self, tenant, id, version):
        with self.connect() as c:
            row = c.execute(
                "SELECT embedding FROM media WHERE tenant=? AND id=? AND state='done' AND embedding_version=?",
                (tenant, id, version),
            ).fetchone()
            if not row:
                raise Missing()
            return np.frombuffer(row[0], dtype="<f4")

    def search(
        self,
        tenant,
        query,
        version,
        limit=20,
        offset=0,
        category=None,
        minimum=0.0,
        keyword=None,
        after=None,
        before=None,
    ):
        # Chunked exact search keeps memory O(batch*dimension + K), not O(library).
        limit = min(limit, 100)
        top = limit + offset
        text = match_expression(keyword or "")
        sql = "SELECT m.id,m.embedding FROM media m WHERE m.tenant=? AND m.state='done' AND m.embedding_version=?"
        args = [tenant, version]
        if category:
            sql += " AND EXISTS(SELECT 1 FROM category_members p WHERE p.tenant=m.tenant AND p.media_id=m.id AND p.category=? AND p.score>=?)"
            args.extend((category, minimum))
        if text:
            sql += " AND m.id IN (SELECT media_id FROM keyword WHERE tenant=? AND keyword MATCH ?)"
            args.extend((tenant, text))
        if after:
            sql += " AND m.captured>=?"
            args.append(after)
        if before:
            sql += " AND m.captured<=?"
            args.append(before)
        query = unit(query)
        heap = []
        with self.connect() as c:
            rows = c.execute(sql, args)
            while batch := rows.fetchmany(512):
                valid = [r for r in batch if len(r["embedding"]) == query.size * 4]
                if not valid:
                    continue
                matrix = np.stack([np.frombuffer(r["embedding"], dtype="<f4") for r in valid])
                scores = matrix @ query
                indexes = np.lexsort((np.asarray([r["id"] for r in valid]), scores))[-top:]
                for i in indexes:
                    entry = (float(scores[i]), valid[i]["id"])
                    if len(heap) < top:
                        heapq.heappush(heap, entry)
                    elif entry > heap[0]:
                        heapq.heapreplace(heap, entry)
        return [
            {"id": id, "score": score}
            for score, id in sorted(heap, reverse=True)[offset : offset + limit]
        ]

    def media_list(self, tenant, after="", limit=50, state=None, category=None, minimum=0):
        """Stable keyset pagination; never materialize predictions, BLOBs or all media."""
        limit = min(limit, 100)
        sql = """SELECT m.id,m.state,m.updated,m.captured,m.embedding_version,
            d.display_name,d.suffix,d.profile,d.preview IS NOT NULL AS has_preview
            FROM media m LEFT JOIN media_details d ON d.tenant=m.tenant AND d.media_id=m.id
            WHERE m.tenant=? AND m.id>?"""
        args = [tenant, after]
        if state:
            sql += " AND m.state=?"
            args.append(state)
        if category:
            sql += """ AND EXISTS(SELECT 1 FROM category_members p WHERE p.tenant=m.tenant
                 AND p.media_id=m.id AND p.category=? AND p.score>=?)"""
            args.extend((category, minimum))
        sql += " ORDER BY m.id LIMIT ?"
        with self.connect() as c:
            return [dict(r) for r in c.execute(sql, (*args, limit))]

    def preview(self, tenant, id):
        with self.connect() as c:
            row = c.execute(
                """SELECT preview FROM media_details WHERE tenant=? AND media_id=? AND preview IS NOT NULL""",
                (tenant, id),
            ).fetchone()
            if not row:
                raise Missing()
            return row[0]

    def keyword_search(self, tenant, text, limit=50):
        expression = match_expression(text)
        if not expression:
            return []
        with self.connect() as c:
            return [
                dict(r)
                for r in c.execute(
                    """SELECT m.id,m.state,d.display_name FROM keyword
                JOIN media m ON m.tenant=keyword.tenant AND m.id=keyword.media_id
                LEFT JOIN media_details d ON d.tenant=m.tenant AND d.media_id=m.id
                WHERE keyword.tenant=? AND keyword MATCH ? AND m.state='done'
                ORDER BY rank LIMIT ?""",
                    (tenant, expression, min(limit, 100)),
                )
            ]

    def correction_log(self, tenant, id, after=0, limit=50):
        with self.connect() as c:
            if not c.execute(
                "SELECT 1 FROM media WHERE tenant=? AND id=?", (tenant, id)
            ).fetchone():
                raise Missing()
            return [
                dict(seq=r[0], category=r[1], action=r[2], **json.loads(r[3]), updated=r[4])
                for r in c.execute(
                    """SELECT seq,category,action,payload,updated FROM correction_history
                    WHERE tenant=? AND media_id=? AND seq>? ORDER BY seq LIMIT ?""",
                    (tenant, id, after, min(limit, 100)),
                )
            ]

    def overview(self, tenant):
        data = self.stats(tenant)
        with self.connect() as c:
            data["categories"] = [
                dict(r)
                for r in c.execute(
                    """SELECT category,count FROM category_counts WHERE tenant=? ORDER BY count DESC,category LIMIT 20""",
                    (tenant,),
                )
            ]
            data["embedding_count"] = c.execute(
                "SELECT count(*) FROM media WHERE tenant=? AND state='done' AND embedding_version IS NOT NULL",
                (tenant,),
            ).fetchone()[0]
            sample = c.execute(
                """SELECT duration FROM media_details WHERE tenant=? AND duration IS NOT NULL
                ORDER BY media_id DESC LIMIT 1000""",
                (tenant,),
            ).fetchall()
            data["duration_sample"] = len(sample)
            data["mean_seconds"] = sum(r[0] for r in sample) / len(sample) if sample else None
        return data

    def categories(self, tenant, prefix, after, limit):
        with self.connect() as c:
            return [
                r[0]
                for r in c.execute(
                    """SELECT category FROM category_counts
              WHERE tenant=? AND category LIKE ? AND category>? ORDER BY category LIMIT ?""",
                    (tenant, prefix + "%", after, limit),
                )
            ]

    def by_category(self, tenant, category, after, limit, minimum=0.0):
        with self.connect() as c:
            return [
                dict(r)
                for r in c.execute(
                    """SELECT m.id,m.hash,m.state,m.updated,m.captured,p.score
              FROM category_members p JOIN media m ON m.tenant=p.tenant AND m.id=p.media_id
              WHERE p.tenant=? AND p.category=? AND p.media_id>? AND p.score>=?
              ORDER BY p.media_id LIMIT ?""",
                    (tenant, category, after, minimum, limit),
                )
            ]

    def jobs(self, tenant, after="", limit=50):
        with self.connect() as c:
            return [
                dict(r)
                for r in c.execute(
                    """SELECT id,media_id,state,attempts,error,created,updated
              FROM jobs WHERE tenant=? AND id>? ORDER BY id LIMIT ?""",
                    (tenant, after, limit),
                )
            ]

    def job(self, tenant, id):
        with self.connect() as c:
            r = c.execute(
                "SELECT id,media_id,state,attempts,error,created,updated FROM jobs WHERE tenant=? AND id=?",
                (tenant, id),
            ).fetchone()
            if not r:
                raise Missing()
            return dict(r)

    def changes(self, tenant, after, limit):
        with self.connect() as c:
            return [
                dict(r)
                for r in c.execute(
                    "SELECT seq,media_id,action,updated FROM tenant_changes WHERE tenant=? AND seq>? ORDER BY seq LIMIT ?",
                    (tenant, after, limit),
                )
            ]

    def stats(self, tenant):
        with self.connect() as c:
            c.execute("BEGIN")
            return {
                "media": dict(
                    c.execute(
                        "SELECT state,count(*) FROM media WHERE tenant=? GROUP BY state", (tenant,)
                    ).fetchall()
                ),
                "jobs": dict(
                    c.execute(
                        "SELECT state,count(*) FROM jobs WHERE tenant=? GROUP BY state", (tenant,)
                    ).fetchall()
                ),
            }

    def integrity(self):
        with self.connect() as c:
            return [r[0] for r in c.execute("PRAGMA integrity_check")]

    def backup(self, destination):
        with self.connect() as c, sqlite3.connect(destination) as out:
            c.backup(out)
