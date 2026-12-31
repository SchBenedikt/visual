"""ANN crash containment and exact-search fallback without model downloads."""

import json
import subprocess
import sys
from importlib.util import find_spec

import numpy as np
import pytest
from fastapi.testclient import TestClient

from visual_core import ann
from visual_core.config import Settings
from visual_core.engine import EMBEDDING_VERSION
from visual_core.model_registry import checksum
from visual_service.http_api import create_app
from visual_service.service import VisualService


def test_worker_native_failure_is_recoverable(monkeypatch):
    def crash(*args, **kwargs):
        raise subprocess.CalledProcessError(-6, args[0])

    monkeypatch.setattr(ann.subprocess, "run", crash)
    with pytest.raises(RuntimeError, match="Isolated FAISS operation failed"):
        ann._call_worker("search", {}, 30)


def test_worker_timeout_is_recoverable(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(ann.subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="Isolated FAISS operation failed"):
        ann._call_worker("search", {}, 30)


def test_isolated_ann_failure_returns_exact_api_results(tmp_path, monkeypatch):
    class QueryEngine:
        def text_embedding(self, text):
            return np.array([1, 0, 0], dtype=np.float32)

    settings = Settings(data=tmp_path / "data", tokens={"alice": "a" * 32})
    service = VisualService(settings, QueryEngine())
    with service.store.connect(write=True) as db:
        db.execute(
            """INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated,
                embedding_version,embedding) VALUES('alice','fixture','hash','p','1','done',0,?,?)""",
            (EMBEDDING_VERSION, np.array([1, 0, 0], dtype="<f4").tobytes()),
        )
    root = ann.index_dir(service.ann.root, "alice", EMBEDDING_VERSION)
    folder = root / "generation"
    folder.mkdir(parents=True)
    # Checksum-consistent, deliberately invalid synthetic index; no native load.
    (folder / "index.faiss").write_bytes(b"not an index")
    (folder / "mapping.sqlite").write_bytes(b"not a mapping")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "tenant": "alice",
                "version": EMBEDDING_VERSION,
                "generation": "generation",
                "dimension": 3,
                "cursor": 0,
                "count": 1,
                "nprobe": 1,
                "index_sha256": checksum(folder / "index.faiss"),
                "mapping_sha256": checksum(folder / "mapping.sqlite"),
            }
        )
    )
    monkeypatch.setattr(ann, "_isolated_runtime", lambda: True)
    calls = []

    def fail(operation, payload, timeout):
        calls.append((operation, timeout))
        raise RuntimeError("Isolated FAISS operation failed")

    monkeypatch.setattr(ann, "_call_worker", fail)
    with TestClient(create_app(settings, service)) as client:
        response = client.post(
            "/api/v1/search",
            json={"text": "test", "approximate": True},
            headers={"Authorization": "Bearer " + "a" * 32},
        )
    assert calls == [("search", 30)]
    assert response.status_code == 200
    assert response.json() == {"mode": "exact", "results": [{"id": "fixture", "score": 1.0}]}


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS native runtime regression")
def test_real_torch_and_faiss_operations_remain_isolated(tmp_path):
    if find_spec("torch") is None or find_spec("faiss") is None:
        pytest.skip("Optional Torch and FAISS are required")
    # Exercise both native runtimes without risking the pytest process; no learned
    # models or private data. FAISS runs only in bounded spawned subprocesses.
    code = '''
import sys
from pathlib import Path
import numpy as np
import torch
from visual_core.ann import Snapshot, build
from visual_core.store import Store

torch.set_num_threads(4)
x = torch.ones((512, 512))
assert (x @ x).sum().item() == 134217728.0
root = Path(sys.argv[1])
store = Store(root / 'db.sqlite')
rng = np.random.default_rng(42)
with store.connect(write=True) as db:
    for i in range(180):
        v = rng.normal(size=16).astype('<f4')
        v /= np.linalg.norm(v)
        db.execute("""INSERT INTO media(tenant,id,hash,pipeline,generation,state,updated,
            embedding_version,embedding) VALUES('alice',?,?,?,'1','done',0,?,?)""",
            (f'a{i}', f'h{i}', 'test', 'v', v.tobytes()))
manifest = build(store, root / 'ann', 'alice', 'v', nlist=4, train_max=180, nprobe=4)
assert manifest['count'] == 180
snapshot = Snapshot(store, root / 'ann')
q = rng.normal(size=16).astype('float32')
hits = snapshot.search('alice', 'v', q, 5)
exact = store.search('alice', q, 'v', 5)
assert hits and [r['id'] for r in hits] == [r['id'] for r in exact], (hits, exact)
assert np.allclose([r['score'] for r in hits], [r['score'] for r in exact], atol=1e-6)
assert snapshot.search('bob', 'v', q, 5) is None
store.delete('alice', hits[0]['id'])
assert snapshot.search('alice', 'v', q, 5) is None
assert 'faiss' not in sys.modules
assert (x @ x).sum().item() == 134217728.0
print('isolated ANN and Torch succeeded')
'''
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert "isolated ANN and Torch succeeded" in result.stdout
