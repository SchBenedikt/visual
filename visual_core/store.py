"""SQLite is authoritative. Foreign keys, tenant-prefixed indexes and fenced job commits."""

import base64
import hashlib
import heapq
import json
import math
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .engine import EMBEDDING_VERSION, unit
from .object_intelligence import decode_mask, geometric_relations, valid_box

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
CREATE TABLE IF NOT EXISTS object_regions(
 tenant TEXT NOT NULL, media_id TEXT NOT NULL, seq INTEGER NOT NULL, generation TEXT NOT NULL,
 version TEXT, vector BLOB, mask TEXT, PRIMARY KEY(tenant,media_id,seq),
 FOREIGN KEY(tenant,media_id,seq) REFERENCES predictions(tenant,media_id,seq) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS object_regions_search ON object_regions(tenant,version,media_id,seq);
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
CREATE TABLE IF NOT EXISTS job_progress(
 job_id TEXT PRIMARY KEY, stage TEXT NOT NULL, frames_completed INTEGER NOT NULL DEFAULT 0,
 frames_planned INTEGER, detector_passes_completed INTEGER NOT NULL DEFAULT 0,
 started REAL NOT NULL, updated REAL NOT NULL,
 FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE CASCADE
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS tenant_reset_epoch(
 tenant TEXT PRIMARY KEY, epoch INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS retired_spool(
 id TEXT PRIMARY KEY, path TEXT NOT NULL
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS tenant_changes_media ON tenant_changes(tenant,media_id,seq DESC);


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
            if version not in (0, 1, 2, 3, 4, 5, 6):
                raise RuntimeError("Unsupported database schema")
            c.executescript(SCHEMA)
            if "detector_passes_completed" not in {
                r[1] for r in c.execute("PRAGMA table_info(job_progress)")
            }:
                c.execute(
                    "ALTER TABLE job_progress ADD COLUMN detector_passes_completed INTEGER NOT NULL DEFAULT 0"
                )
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
            if version < 6:
                c.execute("PRAGMA user_version=6")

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

    def _upload_fence(self, c, tenant, id):
        epoch = c.execute(
            "SELECT epoch FROM tenant_reset_epoch WHERE tenant=?", (tenant,)
        ).fetchone()
        deleted = c.execute(
            """SELECT seq FROM tenant_changes WHERE tenant=? AND media_id=?
                              AND action='delete' ORDER BY seq DESC LIMIT 1""",
            (tenant, id),
        ).fetchone()
        return (epoch[0] if epoch else 0, deleted[0] if deleted else 0)

    def admission_fence(self, tenant):
        """Snapshot at HTTP request admission, before consuming multipart bytes."""
        with self.connect() as c:
            c.execute("BEGIN")
            row = c.execute(
                "SELECT epoch FROM tenant_reset_epoch WHERE tenant=?", (tenant,)
            ).fetchone()
            seq = c.execute(
                "SELECT seq FROM tenant_change_seq WHERE tenant=?", (tenant,)
            ).fetchone()
            return (row[0] if row else 0, seq[0] if seq else 0)

    def upload_fence(self, tenant, id):
        with self.connect() as c:
            c.execute("BEGIN")
            return self._upload_fence(c, tenant, id)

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
        force_reindex=False,
        fence=None,
    ):
        valid_id(id)
        now = time.time()
        job = uuid.uuid4().hex
        generation = uuid.uuid4().hex
        with self.connect(write=True) as c:
            if fence is not None and fence != self._upload_fence(c, tenant, id):
                raise Conflict("index_changed_during_upload")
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
            if force_reindex and existing and existing["hash"] != hash:
                raise ValueError("Reindex requires the same original bytes")
            if (
                not force_reindex
                and existing
                and existing["hash"] == hash
                and existing["pipeline"] == pipeline
            ):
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
            cached = (
                None
                if force_reindex
                else c.execute(
                    """SELECT id,frames,ocr,embedding_version,embedding FROM media
               WHERE tenant=? AND hash=? AND pipeline=? AND state='done' AND id!=? LIMIT 1""",
                    (tenant, hash, pipeline, id),
                ).fetchone()
            )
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
                c.execute(
                    """INSERT INTO object_regions(tenant,media_id,seq,generation,version,vector)
                    SELECT tenant,?,seq,?,version,vector FROM object_regions
                    WHERE tenant=? AND media_id=? AND vector IS NOT NULL""",
                    (id, generation, tenant, cached["id"]),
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
            c.execute(
                """UPDATE job_progress SET stage='retry_wait',updated=? WHERE job_id IN
                         (SELECT id FROM jobs WHERE state='queued')""",
                (time.time(),),
            )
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
            c.execute(
                """INSERT INTO job_progress(job_id,stage,frames_completed,frames_planned,started,updated)
                         VALUES(?,'decoding',0,NULL,?,?) ON CONFLICT(job_id) DO UPDATE SET
                         stage='decoding',frames_completed=0,frames_planned=NULL,detector_passes_completed=0,started=excluded.started,
                         updated=excluded.updated""",
                (row["id"], now, now),
            )
            return dict(row, attempts=row["attempts"] + 1, state="running")

    def progress(self, job, stage, completed=0, planned=None, passes=None):
        """Only the currently running generation can update durable progress."""
        if stage not in {
            "decoding",
            "discovery",
            "detection",
            "semantics",
            "object_evidence",
            "generative",
            "ocr",
            "finalizing",
            "analysis",
        }:
            raise ValueError("Invalid progress stage")
        if not isinstance(completed, int) or completed < 0 or completed > 64:
            raise ValueError("Invalid progress count")
        if planned is not None and (not isinstance(planned, int) or not completed <= planned <= 64):
            raise ValueError("Invalid progress plan")
        if passes is not None and (not isinstance(passes, int) or not 0 <= passes <= 40):
            raise ValueError("Invalid detector pass count")
        if stage == "discovery":
            passes = 0
        with self.connect(write=True) as c:
            if not self._current(c, job):
                return False
            c.execute(
                """UPDATE job_progress SET stage=?,frames_completed=?,frames_planned=?,
                         detector_passes_completed=coalesce(?,detector_passes_completed),updated=?
                         WHERE job_id=?""",
                (stage, completed, planned, passes, time.time(), job["id"]),
            )
            return True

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
            regions = []
            for i, vector in result.get("regions", []):
                if (
                    not isinstance(i, int)
                    or not 0 <= i < len(predictions)
                    or not valid_box(predictions[i].get("box"))
                    or predictions[i]["category"] == "object.other.person"
                ):
                    raise ValueError("Invalid object region")
                vec = unit(vector)
                if not 1 <= vec.size <= 4096:
                    raise ValueError("Invalid region embedding size")
                regions.append(
                    (t, id, i, job["generation"], EMBEDDING_VERSION, vec.astype("<f4").tobytes())
                )
            if len(regions) > 2048:
                raise ValueError("Too many object regions")
            c.executemany(
                "INSERT INTO object_regions(tenant,media_id,seq,generation,version,vector) VALUES(?,?,?,?,?,?)",
                regions,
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
            c.execute(
                "UPDATE job_progress SET stage='done',frames_completed=?,updated=? WHERE job_id=?",
                (len(result["frames"]), now, job["id"]),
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
            c.execute(
                "UPDATE job_progress SET stage=?,updated=? WHERE job_id=?",
                ("retry_wait" if retry else "failed", now, job["id"]),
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
                    "SELECT id,path FROM retired_spool UNION ALL SELECT id,path FROM jobs WHERE state='cancelled' AND path IS NOT NULL LIMIT 128"
                )
            ]

    def clear_path(self, id):
        with self.connect(write=True) as c:
            c.execute("UPDATE jobs SET path=NULL WHERE id=? AND state='cancelled'", (id,))
            c.execute("DELETE FROM retired_spool WHERE id=?", (id,))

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
                c.execute(
                    "UPDATE job_progress SET stage='cancelled',updated=? WHERE job_id=?",
                    (now, job_id),
                )
                self.change(c, tenant, r["media_id"], "upsert")
                return "cancelled"
            return r["state"]

    def _delete_media(self, c, tenant, id):
        if not c.execute("DELETE FROM media WHERE tenant=? AND id=?", (tenant, id)).rowcount:
            raise Missing()
        c.execute("DELETE FROM exclusions WHERE tenant=? AND id=?", (tenant, id))
        # Never delete a path which may be in use. The single worker drains the
        # retirement queue after its current inference finishes.
        c.execute(
            """INSERT OR IGNORE INTO retired_spool SELECT id,path FROM jobs
                     WHERE tenant=? AND media_id=? AND path IS NOT NULL""",
            (tenant, id),
        )
        c.execute("DELETE FROM jobs WHERE tenant=? AND media_id=?", (tenant, id))
        self._clear_keywords(c, tenant, id)
        self.change(c, tenant, id, "delete")

    def delete(self, tenant, id):
        valid_id(id)
        with self.connect(write=True) as c:
            self._delete_media(c, tenant, id)

    def delete_batch(self, tenant, ids):
        if not 1 <= len(ids) <= 100 or len(set(ids)) != len(ids):
            raise ValueError("Select 1–100 unique media identifiers")
        for id in ids:
            valid_id(id)
        with self.connect(write=True) as c:
            for id in ids:
                self._delete_media(c, tenant, id)
            return len(ids)

    def clear_previews(self, tenant, ids=None):
        if ids is not None:
            if not 1 <= len(ids) <= 100 or len(set(ids)) != len(ids):
                raise ValueError("Select 1–100 unique media identifiers")
            for id in ids:
                valid_id(id)
        with self.connect(write=True) as c:
            where = "tenant=? AND preview IS NOT NULL"
            args = [tenant]
            if ids is not None:
                marks = ",".join("?" for _ in ids)
                if c.execute(
                    f"SELECT count(*) FROM media WHERE tenant=? AND id IN ({marks})", (tenant, *ids)
                ).fetchone()[0] != len(ids):
                    raise Missing()
                where += f" AND media_id IN ({marks})"
                args.extend(ids)
            count = c.execute("SELECT count(*) FROM media_details WHERE " + where, args).fetchone()[
                0
            ]
            if not count:
                return 0
            cursor = c.execute(
                "SELECT seq FROM tenant_change_seq WHERE tenant=?", (tenant,)
            ).fetchone()
            rev = cursor[0] if cursor else 0
            c.execute(
                """INSERT INTO tenant_changes(tenant,seq,media_id,action,updated)
                         SELECT tenant,?+row_number() OVER(ORDER BY media_id),media_id,'upsert',?
                         FROM media_details WHERE """
                + where,
                (rev, time.time(), *args),
            )
            c.execute(
                """INSERT INTO tenant_change_seq VALUES(?,?) ON CONFLICT(tenant)
                         DO UPDATE SET seq=excluded.seq""",
                (tenant, rev + count),
            )
            c.execute(
                "UPDATE object_regions SET mask=NULL WHERE tenant=? AND media_id IN (SELECT media_id FROM media_details WHERE "
                + where
                + ")",
                (tenant, *args),
            )
            return c.execute("UPDATE media_details SET preview=NULL WHERE " + where, args).rowcount

    def clear_finished_jobs(self, tenant):
        with self.connect(write=True) as c:
            # Cancelled jobs with staged data remain until the worker has
            # safely removed their source. Never erase active jobs.
            return c.execute(
                """DELETE FROM jobs WHERE tenant=? AND state IN ('done','failed','cancelled')
                               AND path IS NULL""",
                (tenant,),
            ).rowcount

    def _reset_plan(self, c, tenant):
        cursor = c.execute("SELECT seq FROM tenant_change_seq WHERE tenant=?", (tenant,)).fetchone()
        plan = {
            "revision": cursor[0] if cursor else 0,
            "media": c.execute("SELECT count(*) FROM media WHERE tenant=?", (tenant,)).fetchone()[
                0
            ],
            "previews": c.execute(
                "SELECT count(*) FROM media_details WHERE tenant=? AND preview IS NOT NULL",
                (tenant,),
            ).fetchone()[0],
            "region_embeddings": c.execute(
                "SELECT count(*) FROM object_regions WHERE tenant=? AND vector IS NOT NULL",
                (tenant,),
            ).fetchone()[0],
            "masks": c.execute(
                "SELECT count(*) FROM object_regions WHERE tenant=? AND mask IS NOT NULL", (tenant,)
            ).fetchone()[0],
            "corrections": c.execute(
                "SELECT count(*) FROM corrections WHERE tenant=?", (tenant,)
            ).fetchone()[0],
            "correction_history": c.execute(
                "SELECT count(*) FROM correction_history WHERE tenant=?", (tenant,)
            ).fetchone()[0],
            "exclusions": c.execute(
                "SELECT count(*) FROM exclusions WHERE tenant=?", (tenant,)
            ).fetchone()[0],
            "jobs": c.execute("SELECT count(*) FROM jobs WHERE tenant=?", (tenant,)).fetchone()[0],
            "active_jobs": c.execute(
                "SELECT count(*) FROM jobs WHERE tenant=? AND state IN ('queued','running')",
                (tenant,),
            ).fetchone()[0],
        }
        epoch = c.execute(
            "SELECT epoch FROM tenant_reset_epoch WHERE tenant=?", (tenant,)
        ).fetchone()
        plan["plan_token"] = hashlib.sha256(
            dumps([tenant, epoch[0] if epoch else 0, plan]).encode()
        ).hexdigest()
        return plan

    def reset_plan(self, tenant):
        with self.connect() as c:
            c.execute("BEGIN")
            return self._reset_plan(c, tenant)

    def reset(self, tenant, revision, plan_token, confirmation, clear_exclusions=False):
        if confirmation != "RESET INDEX":
            raise ValueError("Typed reset confirmation required")
        with self.connect(write=True) as c:
            plan = self._reset_plan(c, tenant)
            if revision != plan["revision"] or plan_token != plan["plan_token"]:
                raise Conflict("index_changed")
            now = time.time()
            # Preserve a tenant-local contiguous change feed. No Python list
            # of the tenant's media IDs; use one set-based insertion.
            c.execute(
                """INSERT INTO tenant_changes(tenant,seq,media_id,action,updated)
                         SELECT tenant,?+row_number() OVER(ORDER BY id),id,'delete',?
                         FROM media WHERE tenant=?""",
                (revision, now, tenant),
            )
            c.execute(
                """INSERT INTO tenant_change_seq(tenant,seq) VALUES(?,?)
                         ON CONFLICT(tenant) DO UPDATE SET seq=excluded.seq""",
                (tenant, revision + plan["media"]),
            )
            c.execute(
                """INSERT INTO tenant_reset_epoch VALUES(?,1)
                         ON CONFLICT(tenant) DO UPDATE SET epoch=epoch+1""",
                (tenant,),
            )
            c.execute(
                """INSERT OR IGNORE INTO retired_spool SELECT id,path FROM jobs
                         WHERE tenant=? AND path IS NOT NULL""",
                (tenant,),
            )
            c.execute("DELETE FROM jobs WHERE tenant=?", (tenant,))
            c.execute(
                "DELETE FROM keyword WHERE rowid IN (SELECT docid FROM keyword_doc WHERE tenant=?)",
                (tenant,),
            )
            c.execute("DELETE FROM keyword_doc WHERE tenant=?", (tenant,))
            c.execute("DELETE FROM media WHERE tenant=?", (tenant,))
            if clear_exclusions:
                c.execute("DELETE FROM exclusions WHERE tenant=?", (tenant,))
            return {
                **plan,
                "revision": revision + plan["media"],
                "exclusions_cleared": plan["exclusions"] if clear_exclusions else 0,
            }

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

    def _object(self, c, tenant, id, seq, generation):
        row = c.execute(
            """SELECT m.generation,m.frames,p.payload,r.vector,r.version,r.mask,d.preview
            FROM media m JOIN predictions p ON p.tenant=m.tenant AND p.media_id=m.id
            JOIN media_details d ON d.tenant=m.tenant AND d.media_id=m.id
            LEFT JOIN object_regions r ON r.tenant=p.tenant AND r.media_id=p.media_id AND r.seq=p.seq AND r.generation=m.generation
            WHERE m.tenant=? AND m.id=? AND p.seq=? AND m.state='done'
            AND NOT EXISTS(SELECT 1 FROM corrections f WHERE f.tenant=p.tenant AND f.media_id=p.media_id AND f.category=p.category AND f.action='reject')""",
            (tenant, id, seq),
        ).fetchone()
        if not row:
            raise Missing()
        if row["generation"] != generation:
            raise Conflict("index_changed")
        pred = json.loads(row["payload"])
        if not valid_box(pred.get("box")) or pred["kind"] != "object":
            raise Missing()
        return row, pred

    def object_intelligence(self, tenant, id):
        with self.connect() as c:
            c.execute("BEGIN")
            m = c.execute(
                "SELECT generation,state,frames FROM media WHERE tenant=? AND id=?", (tenant, id)
            ).fetchone()
            if not m or m["state"] != "done":
                raise Missing()
            rows = []
            for r in c.execute(
                """SELECT p.seq,p.payload,r.vector IS NOT NULL AS has_embedding,r.mask
                FROM predictions p LEFT JOIN object_regions r ON r.tenant=p.tenant AND r.media_id=p.media_id AND r.seq=p.seq AND r.generation=?
                WHERE p.tenant=? AND p.media_id=? AND p.kind='object' AND NOT EXISTS(SELECT 1 FROM corrections f WHERE f.tenant=p.tenant AND f.media_id=p.media_id AND f.category=p.category AND f.action='reject') ORDER BY p.seq LIMIT 513""",
                (m["generation"], tenant, id),
            ):
                pred = json.loads(r["payload"])
                if valid_box(pred.get("box")):
                    rows.append(
                        dict(
                            pred,
                            seq=r["seq"],
                            has_embedding=bool(r["has_embedding"]),
                            mask=json.loads(r["mask"]) if r["mask"] else None,
                        )
                    )
            detail = c.execute(
                "SELECT analysis FROM media_details WHERE tenant=? AND media_id=?", (tenant, id)
            ).fetchone()
            analysis = json.loads(detail[0] or "{}") if detail else {}
            captions = [
                dict(f["generative"], timestamp=f.get("timestamp"))
                for f in analysis.get("frames", [])
                if "generative" in f
            ]
            return {
                "generation": m["generation"],
                "objects": rows[:512],
                "truncated": len(rows) > 512,
                "relations": geometric_relations(rows),
                "captions": captions,
            }

    def segment_input(self, tenant, id, seq, generation):
        with self.connect() as c:
            row, pred = self._object(c, tenant, id, seq, generation)
            frames = json.loads(row["frames"] or "[]")
            if not row["preview"] or not frames or pred.get("timestamp") != frames[0]:
                raise ValueError("Segmentation requires retained preview of selected frame")
            return row["preview"], pred["box"], json.loads(row["mask"]) if row["mask"] else None

    def save_segment(self, tenant, id, seq, generation, preview, mask):
        decode_mask(mask)  # Validate bounded pixel encoding before storage.
        with self.connect(write=True) as c:
            row, _ = self._object(c, tenant, id, seq, generation)
            if row["preview"] != preview:
                raise Conflict("preview_changed")
            if (
                row["mask"] is None
                and c.execute(
                    "SELECT count(*) FROM object_regions WHERE tenant=? AND media_id=? AND mask IS NOT NULL",
                    (tenant, id),
                ).fetchone()[0]
                >= 16
            ):
                raise ValueError("Per-media mask limit reached")
            c.execute(
                """INSERT INTO object_regions(tenant,media_id,seq,generation,mask) VALUES(?,?,?,?,?)
              ON CONFLICT(tenant,media_id,seq) DO UPDATE SET mask=excluded.mask""",
                (tenant, id, seq, generation, dumps(mask)),
            )
            self.change(c, tenant, id, "upsert")

    def similar_objects(self, tenant, id, seq, generation, limit=12, category_only=False):
        if not 1 <= limit <= 12:
            raise ValueError("Invalid object search limit")
        with self.connect() as c:
            c.execute("BEGIN")
            row, pred = self._object(c, tenant, id, seq, generation)
            if row["vector"] is None or row["version"] != EMBEDDING_VERSION:
                raise Missing()
            query = unit(np.frombuffer(row["vector"], dtype="<f4"))
            sql = """SELECT r.media_id,r.seq,r.vector FROM object_regions r JOIN predictions p
                ON p.tenant=r.tenant AND p.media_id=r.media_id AND p.seq=r.seq
                JOIN media m ON m.tenant=r.tenant AND m.id=r.media_id AND m.generation=r.generation
                WHERE r.tenant=? AND r.version=? AND m.state='done' AND r.vector IS NOT NULL
                AND NOT(r.media_id=? AND r.seq=?) AND NOT EXISTS(SELECT 1 FROM corrections f WHERE f.tenant=p.tenant AND f.media_id=p.media_id AND f.category=p.category AND f.action='reject')"""
            args = [tenant, EMBEDDING_VERSION, id, seq]
            if category_only:
                sql += " AND p.category=?"
                args.append(pred["category"])
            heap = []
            cursor = c.execute(sql, args)
            while batch := cursor.fetchmany(512):
                valid = [r for r in batch if len(r["vector"]) == query.size * 4]
                if not valid:
                    continue
                score = np.stack([np.frombuffer(r["vector"], dtype="<f4") for r in valid]) @ query
                for i in np.argsort(score)[-limit:]:
                    value = (float(score[i]), valid[i]["media_id"], valid[i]["seq"])
                    if len(heap) < limit:
                        heapq.heappush(heap, value)
                    elif value > heap[0]:
                        heapq.heapreplace(heap, value)
            results = []
            for score, media_id, idx in sorted(heap, reverse=True):
                r = c.execute(
                    """SELECT p.payload,d.preview,m.frames FROM predictions p JOIN media_details d ON d.tenant=p.tenant AND d.media_id=p.media_id JOIN media m ON m.tenant=p.tenant AND m.id=p.media_id WHERE p.tenant=? AND p.media_id=? AND p.seq=?""",
                    (tenant, media_id, idx),
                ).fetchone()
                p = json.loads(r["payload"])
                frames = json.loads(r["frames"] or "[]")
                first = frames[0] if frames else None
                preview = (
                    base64.b64encode(r["preview"]).decode()
                    if frames and p.get("timestamp") == first and r["preview"]
                    else None
                )
                results.append(
                    {
                        "id": media_id,
                        "seq": idx,
                        "category": p["category"],
                        "box": p["box"],
                        "timestamp": p.get("timestamp"),
                        "score": score,
                        "preview": preview,
                        "preview_timestamp": first,
                    }
                )
            return {
                "results": results,
                "score_type": "cosine_similarity",
                "model": EMBEDDING_VERSION,
            }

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

    def gallery(self, tenant, after="", limit=12, category=None, state="done"):
        """Bounded keyset gallery: thumbnails and selected-object boxes in one read snapshot.

        Images without retained previews are still returned. A material/scene
        match, a manual tag, or a detection only on a later video frame never
        receives a fabricated thumbnail box.
        """
        if not 1 <= limit <= 12:
            raise ValueError("Gallery page size must be 1–12")
        if category and state != "done":
            raise ValueError("Category gallery uses completed media")
        columns = """m.id,m.state,m.captured,m.frames,d.display_name,d.suffix,
                     CASE WHEN length(d.preview)<=262144 THEN d.preview END AS preview"""
        with self.connect() as c:
            c.execute("BEGIN")
            if category:
                total_row = c.execute(
                    "SELECT count FROM category_counts WHERE tenant=? AND category=?",
                    (tenant, category),
                ).fetchone()
                total = int(total_row[0]) if total_row else 0
                # category_members_lookup supports the tenant/category/media_id keyset.
                rows = c.execute(
                    f"""SELECT {columns},p.score AS match_score
                    FROM category_members p
                    JOIN media m ON m.tenant=p.tenant AND m.id=p.media_id
                    LEFT JOIN media_details d ON d.tenant=m.tenant AND d.media_id=m.id
                    WHERE p.tenant=? AND p.category=? AND p.media_id>? AND m.state='done'
                    ORDER BY p.media_id LIMIT ?""",
                    (tenant, category, after, limit + 1),
                ).fetchall()
            else:
                total = c.execute(
                    "SELECT count(*) FROM media WHERE tenant=? AND state=?", (tenant, state)
                ).fetchone()[0]
                rows = c.execute(
                    f"""SELECT {columns},NULL AS match_score FROM media m
                    LEFT JOIN media_details d ON d.tenant=m.tenant AND d.media_id=m.id
                    WHERE m.tenant=? AND m.state=? AND m.id>? ORDER BY m.id LIMIT ?""",
                    (tenant, state, after, limit + 1),
                ).fetchall()
            next_cursor = rows[limit - 1]["id"] if len(rows) > limit else None
            page = rows[:limit]
            ids = [r["id"] for r in page]
            counts = {}
            selected = {}
            if category and ids:
                marks = ",".join("?" for _ in ids)
                # Compare the selected detection timestamp to the first sampled
                # frame (the only image the retained preview represents).
                where = f"p.tenant=? AND p.category=? AND p.media_id IN ({marks}) AND json_type(p.payload,'$.box')='array'"
                join = "FROM predictions p JOIN media m ON m.tenant=p.tenant AND m.id=p.media_id"
                same_frame = (
                    "json_extract(p.payload,'$.timestamp') IS json_extract(m.frames,'$[0]')"
                )
                for r in c.execute(
                    f"""SELECT p.media_id,count(*) AS localized_total,
                    sum(CASE WHEN {same_frame} THEN 1 ELSE 0 END) AS preview_box_count
                    {join} WHERE {where} GROUP BY p.media_id""",
                    (tenant, category, *ids),
                ):
                    counts[r["media_id"]] = (r["localized_total"], r["preview_box_count"])
                # Bound returned predictions per card even if an image or sampled
                # video contains many instances; total count remains exact.
                for r in c.execute(
                    f"""SELECT media_id,payload FROM (
                    SELECT p.media_id,p.payload,row_number() OVER(PARTITION BY p.media_id ORDER BY p.score DESC,p.seq) AS rn
                    {join} WHERE {where} AND {same_frame}) WHERE rn<=128
                    ORDER BY media_id,rn""",
                    (tenant, category, *ids),
                ):
                    pred = json.loads(r["payload"])
                    box = pred.get("box")
                    if (
                        not isinstance(box, list)
                        or len(box) != 4
                        or not all(
                            isinstance(v, (float, int)) and math.isfinite(v) and 0 <= v <= 1
                            for v in box
                        )
                    ):
                        continue
                    if not box[0] < box[2] or not box[1] < box[3]:
                        continue
                    # Select only the actual matching category, not corrections,
                    # other objects or image-level semantic hypotheses.
                    selected.setdefault(r["media_id"], []).append(
                        {
                            k: pred.get(k)
                            for k in (
                                "category",
                                "box",
                                "score",
                                "uncertain",
                                "timestamp",
                                "source",
                                "sources",
                                "model",
                                "score_type",
                                "edge_truncated",
                                "competing_labels",
                                "evidence_level",
                                "crop_evidence",
                            )
                        }
                    )
            result = []
            for row in page:
                item = dict(row)
                preview = item.pop("preview")
                frames = json.loads(item.pop("frames") or "[]")
                item["preview_base64"] = (
                    base64.b64encode(preview).decode("ascii") if preview else None
                )
                item["preview_timestamp"] = frames[0] if frames else None
                total_boxes, current_boxes = counts.get(item["id"], (0, 0))
                item["localized_total"] = total_boxes
                item["preview_box_count"] = current_boxes
                item["boxes"] = selected.get(item["id"], [])
                item["preview_boxes_truncated"] = current_boxes > len(item["boxes"])
                result.append(item)
            return {
                "results": result,
                "total": total,
                "next_cursor": next_cursor,
                "category": category,
                "limit": limit,
            }

    def category_directory(self, tenant, kind="all", query="", after="", limit=50):
        """Tenant-only indexed taxonomy entries with exact media counts."""
        prefixes = {"objects": "object.", "scenes": "scene.", "materials": "material.", "all": ""}
        if kind not in {*prefixes, "context"} or not 1 <= limit <= 100:
            raise ValueError("Invalid category directory query")
        normalized = re.sub(r"[^a-z0-9]+", "_", query.casefold()).strip("_")
        sql = "SELECT category,count FROM category_counts WHERE tenant=? AND category>?"
        args = [tenant, after]
        if kind == "context":
            sql += " AND (category LIKE 'scene.%' OR category LIKE 'activity.%' OR category LIKE 'event.%' OR category LIKE 'attribute.%' OR category LIKE 'material.%')"
        elif prefixes[kind]:
            sql += " AND category LIKE ?"
            args.append(prefixes[kind] + "%")
        if normalized:
            from .vocabulary import ALIASES

            alias = ALIASES.get(query.casefold().strip().replace("_", " "))
            sql += " AND (instr(category,?)>0 OR category=?)"
            args.extend((normalized, alias or ""))
        sql += " ORDER BY category LIMIT ?"
        with self.connect() as c:
            rows = c.execute(sql, (*args, limit + 1)).fetchall()
        from .taxonomy import CATEGORIES

        result = []
        for r in rows[:limit]:
            info = CATEGORIES.get(r["category"], {})
            result.append(
                {
                    "category": r["category"],
                    "label": info.get("en", r["category"].rsplit(".", 1)[-1].replace("_", " ")),
                    "parent": info.get("parent", r["category"].rsplit(".", 1)[0]),
                    "count": r["count"],
                }
            )
        return {
            "results": result,
            "next_cursor": result[-1]["category"] if len(rows) > limit else None,
        }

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

    def _job_summary(self, row):
        out = dict(row)
        stage = out.pop("stage")
        started = out.pop("started")
        progress_updated = out.pop("progress_updated")
        completed = out.pop("frames_completed")
        planned = out.pop("frames_planned")
        detector_passes = out.pop("detector_passes_completed")
        state = out["state"]
        if state in ("done", "failed", "cancelled"):
            stage = state
        elif state == "queued":
            stage = "retry_wait" if out["attempts"] else "queued"
        elif not stage:
            stage = "analysis"
        out["progress"] = {
            "stage": stage,
            "frames_completed": completed,
            "frames_planned": planned,
            "detector_passes_completed": detector_passes,
            "started": started,
            "updated": progress_updated,
            "elapsed_seconds": max(
                0, (time.time() if state == "running" else out["updated"]) - started
            )
            if started is not None
            else None,
        }
        return out

    def jobs(self, tenant, after="", limit=50, state=None):
        sql = """SELECT j.id,j.media_id,j.state,j.attempts,j.error,j.created,j.updated,
                      p.stage,p.frames_completed,p.frames_planned,p.detector_passes_completed,p.started,p.updated AS progress_updated
               FROM jobs j LEFT JOIN job_progress p ON p.job_id=j.id WHERE j.tenant=? AND j.id>?"""
        args = [tenant, after]
        if state:
            sql += " AND j.state=?"
            args.append(state)
        sql += " ORDER BY j.id LIMIT ?"
        with self.connect() as c:
            return [self._job_summary(r) for r in c.execute(sql, (*args, limit))]

    def job(self, tenant, id):
        with self.connect() as c:
            r = c.execute(
                """SELECT j.id,j.media_id,j.state,j.attempts,j.error,j.created,j.updated,
                            p.stage,p.frames_completed,p.frames_planned,p.detector_passes_completed,p.started,p.updated AS progress_updated
                            FROM jobs j LEFT JOIN job_progress p ON p.job_id=j.id
                            WHERE j.tenant=? AND j.id=?""",
                (tenant, id),
            ).fetchone()
            if not r:
                raise Missing()
            return self._job_summary(r)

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
