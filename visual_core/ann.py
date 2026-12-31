"""Optional per-tenant immutable FAISS IVF-SQ8 snapshots with exact reranking.

SQLite is authoritative. A snapshot is usable only at its matching change cursor,
model version and tenant. Stale or unavailable snapshots fall back to exact queries.
Index files are trusted local artifacts; no upload or remote index loading.
"""

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .engine import unit
from .model_registry import checksum


def cursor(c, tenant):
    return int(
        c.execute(
            "SELECT coalesce(max(seq),0) FROM tenant_changes WHERE tenant=?", (tenant,)
        ).fetchone()[0]
    )


def index_dir(root, tenant, version):
    name = hashlib.sha256((tenant + "\0" + version).encode()).hexdigest()
    return Path(root) / name


def build(store, root, tenant, version, nlist=128, train_max=16384, nprobe=128):
    import faiss

    if not (1 <= nlist <= 1024 and nlist * 39 <= train_max <= 65536):
        raise ValueError("Invalid training limits")
    dest = index_dir(root, tenant, version)
    dest.mkdir(parents=True, exist_ok=True, mode=0o700)
    faiss.omp_set_num_threads(min(4, os.cpu_count() or 1))
    with tempfile.TemporaryDirectory(dir=dest) as tmp, store.connect() as c:
        tmp = Path(tmp)
        c.execute("BEGIN")
        seq = cursor(c, tenant)
        count = c.execute(
            "SELECT count(*) FROM media WHERE tenant=? AND embedding_version=? AND state='done'",
            (tenant, version),
        ).fetchone()[0]
        if count < nlist * 39:
            raise ValueError("Insufficient vectors for IVF training")
        select = (
            "SELECT id,embedding FROM media WHERE tenant=? AND embedding_version=? AND state='done'"
        )
        # Deterministic, spread sampling of the ordered snapshot. Do not retain all vectors.
        sample = []
        step = max(1, count // train_max)
        offset = 0
        rows = c.execute(select + " ORDER BY id", (tenant, version))
        while batch := rows.fetchmany(512):
            for r in batch:
                if offset % step == 0 and len(sample) < train_max:
                    sample.append(np.frombuffer(r["embedding"], dtype="<f4").copy())
                offset += 1
        matrix = np.stack(sample)
        dimension = matrix.shape[1]
        quantizer = faiss.IndexFlatIP(dimension)
        index = faiss.IndexIVFScalarQuantizer(
            quantizer, dimension, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
        )
        index.train(matrix)
        del matrix, sample
        mapping = sqlite3.connect(tmp / "mapping.sqlite")
        mapping.execute(
            "CREATE TABLE mapping(idx INTEGER PRIMARY KEY, media_id TEXT NOT NULL UNIQUE)"
        )
        rows = c.execute(select + " ORDER BY id", (tenant, version))
        index_offset = 0
        while batch := rows.fetchmany(1024):
            vectors = np.stack([np.frombuffer(r["embedding"], dtype="<f4") for r in batch])
            if vectors.shape[1] != dimension:
                raise ValueError("Incompatible embedding dimensions")
            index.add(vectors)
            mapping.executemany(
                "INSERT INTO mapping VALUES(?,?)",
                [(index_offset + i, r["id"]) for i, r in enumerate(batch)],
            )
            index_offset += len(batch)
        mapping.commit()
        mapping.close()
        index.nprobe = min(nprobe, nlist)
        faiss.write_index(index, str(tmp / "index.faiss"))
        manifest = {
            "tenant": tenant,
            "version": version,
            "cursor": seq,
            "count": count,
            "dimension": dimension,
            "nlist": nlist,
            "nprobe": index.nprobe,
            "index_sha256": checksum(tmp / "index.faiss"),
            "mapping_sha256": checksum(tmp / "mapping.sqlite"),
            "built": time.time(),
        }
        # Side-by-side files become visible as a generation; manifest published last.
        # Mixed generations are rejected by checksums, and existing cached readers use
        # exact database verification. No stale mapping can produce unauthorized results.
        generation = f"{seq}-{time.time_ns()}"
        final = dest / generation
        final.mkdir(mode=0o700)
        for file in ("index.faiss", "mapping.sqlite"):
            os.replace(tmp / file, final / file)
        manifest["generation"] = generation
        pending = dest / ("manifest-" + generation + ".tmp")
        pending.write_text(json.dumps(manifest))
        os.replace(pending, dest / "manifest.json")
        return manifest


class Snapshot:
    def __init__(self, store, root):
        self.store = store
        self.root = Path(root).resolve()
        self.lock = threading.RLock()
        self.cached = None

    def search(self, tenant, version, query, limit):
        with self.lock:
            try:
                return self._search(tenant, version, query, limit)
            except (OSError, ValueError, RuntimeError, ImportError, sqlite3.Error, KeyError):
                return None

    def _search(self, tenant, version, query, limit):
        import faiss

        from .store import valid_id

        dest = index_dir(self.root, tenant, version)
        manifest = json.loads((dest / "manifest.json").read_text())
        if manifest["tenant"] != tenant or manifest["version"] != version:
            return None
        q = unit(query)
        if q.size != manifest["dimension"]:
            return None
        generation = valid_id(manifest["generation"])
        folder = dest / generation
        with self.store.connect() as c:
            c.execute("BEGIN")
            if cursor(c, tenant) != manifest["cursor"]:
                return None
            cachekey = (
                tenant,
                version,
                generation,
                manifest["index_sha256"],
                manifest["mapping_sha256"],
            )
            if self.cached is None or self.cached[0] != cachekey:
                if (
                    checksum(folder / "index.faiss") != manifest["index_sha256"]
                    or checksum(folder / "mapping.sqlite") != manifest["mapping_sha256"]
                ):
                    return None
                faiss.omp_set_num_threads(min(4, os.cpu_count() or 1))
                index = faiss.read_index(str(folder / "index.faiss"))
                if index.d != q.size or index.ntotal != manifest["count"]:
                    return None
                index.nprobe = manifest["nprobe"]
                self.cached = (cachekey, index)
            _, indices = self.cached[1].search(q[None, :], min(manifest["count"], limit * 8))
            ids = [int(i) for i in indices[0] if i >= 0]
            if not ids:
                return []
            with sqlite3.connect(
                f"{(folder / 'mapping.sqlite').as_uri()}?mode=ro", uri=True
            ) as mapping:
                placeholders = ",".join("?" * len(ids))
                media = [
                    r[0]
                    for r in mapping.execute(
                        f"SELECT media_id FROM mapping WHERE idx IN ({placeholders})", ids
                    )
                ]
            results = []
            for offset in range(0, len(media), 400):
                batch = media[offset : offset + 400]
                placeholders = ",".join("?" * len(batch))
                for r in c.execute(
                    f"""SELECT id,embedding FROM media WHERE tenant=? AND embedding_version=? AND state='done'
                       AND id IN ({placeholders})""",
                    (tenant, version, *batch),
                ):
                    v = np.frombuffer(r["embedding"], dtype="<f4")
                    if v.size == q.size:
                        results.append({"id": r["id"], "score": float(v @ q)})
            return sorted(results, key=lambda r: (r["score"], r["id"]), reverse=True)[:limit]
