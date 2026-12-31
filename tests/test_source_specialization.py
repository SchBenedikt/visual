"""Strict closed-source invariant, bounded raw diagnostics and frozen queue policy."""

import io
import json
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image
from test_core import FixtureEngine, png

from scripts.evaluate_official import COCO_NAMES as EVAL_NAMES
from visual_core.config import Settings
from visual_core.engine import Engine, Options, resolve_specialization
from visual_core.model_registry import MODELS
from visual_core.source_specialization import (
    CLOSED_IDS,
    COCO_NAMES,
    MAX_DIAGNOSTICS,
    owl_labels,
    specialize,
)
from visual_core.taxonomy import object_id
from visual_service.service import VisualService


def row(category, score, model="baseline", box=None, **kw):
    return {
        "kind": "object",
        "category": category,
        "score": score,
        "model": model,
        "revision": "fixture",
        "box": box or [0.1, 0.1, 0.3, 0.3],
        "uncertain": True,
        "score_type": "detector_score",
        **kw,
    }


def manifest(root, key):
    path = root / MODELS[key][0].split("/")[-1]
    path.mkdir(parents=True, exist_ok=True)
    (path / "visual-manifest.json").write_text("{}")


def test_exact_taxonomy_and_bounded_joint_competition():
    assert COCO_NAMES == EVAL_NAMES
    assert CLOSED_IDS == frozenset(object_id(x) for x in EVAL_NAMES) and len(CLOSED_IDS) == 80
    labels = owl_labels([])
    assert CLOSED_IDS <= set(labels) and len(labels) <= 180
    assert "object.accessory.headphones" not in CLOSED_IDS


def test_strict_closed_invariant_and_vector_remapping():
    baseline = [
        row("object.animal.dog", 0.7),
        row("object.nature.tree", 0.3),
        row("object.household.cup", 0.41, "dino"),
        row("object.custom.widget", 0.8, "custom"),
    ]
    alternative = [
        row("object.animal.dog", 0.9, "owl"),
        row("object.nature.tree", 0.66, "owl", objectness_raw=0.8, score_type="owlv2_raw_score"),
        row("object.vehicle.boat", 0.95, "owl", supporting_models=["dino", "florence"]),
        row("object.custom.widget", 0.8, "custom"),
        row("object.structure.mural", 0.6, "owl"),
    ]
    # Fix intentionally invalid broad prefix? Category is valid diagnostic text,
    # routing only depends on exact closed membership.
    old = deepcopy(baseline)
    rows, vectors, detail = specialize(
        baseline,
        alternative,
        [(0, np.array([1])), (1, np.array([2])), (2, np.array([3])), (3, np.array([4]))],
        [(1, np.array([5])), (4, np.array([6]))],
    )
    assert baseline == old
    assert rows[:3] == [baseline[0], baseline[2], baseline[3]]
    assert rows[3:] == [alternative[1], alternative[4]]
    assert [(i, int(v[0])) for i, v in vectors] == [(0, 1), (1, 3), (2, 4), (3, 5), (4, 6)]
    assert detail["closed_baseline_count"] == 2 and detail["broad_alternative_count"] == 2
    assert detail["novel_closed_enabled"] is False
    assert {r["category"] for r in detail["alternate_proposals"]} == {
        "object.animal.dog",
        "object.vehicle.boat",
        "object.nature.tree",
    }
    assert all(r["score"] != 0.95 for r in rows)


def test_diagnostics_bounded_no_embedding_or_crop_bytes():
    baseline = [
        row("object.nature.tree", 0.5 + i / 100000, embedding=[1, 2], crop=b"not persisted")
        for i in range(MAX_DIAGNOSTICS + 4)
    ]
    alternative = [
        row("object.vehicle.car", 0.9, "owl", box=[0, 0, 0, 1]),
        row("object.nature.tree", 0.8, "owl"),
    ]
    rows, vectors, detail = specialize(baseline, alternative, [], [])
    assert rows == [alternative[1]] and not vectors
    assert (
        detail["alternate_proposal_count"] == MAX_DIAGNOSTICS + 4
        and detail["alternate_proposals_truncated"]
    )
    assert len(detail["alternate_proposals"]) == MAX_DIAGNOSTICS
    assert all("embedding" not in x and "crop" not in x for x in detail["alternate_proposals"])
    json.dumps(detail, allow_nan=False)


def test_automatic_policy_resolves_only_verified_manifests_and_frozen_jobs(tmp_path):
    settings = Settings(
        data=tmp_path / "data",
        models=tmp_path / "models",
        tokens={"test": "x" * 32},
        max_upload=2000,
    )
    assert resolve_specialization(settings.models, Options()).source_specialization is False
    manifest(settings.models, "open_vocabulary_owl")
    assert resolve_specialization(settings.models, Options()).source_specialization is False
    svc = VisualService(settings, FixtureEngine())
    first = svc.submit("test", "old", io.BytesIO(png()), "x.png")
    manifest(settings.models, "open_vocabulary")
    second = svc.submit("test", "new", io.BytesIO(png()), "x.png")
    with svc.store.connect() as c:
        opts = {r["id"]: json.loads(r["options"]) for r in c.execute("SELECT id,options FROM jobs")}
    assert opts[first["job_id"]]["source_specialization"] is False
    assert opts[second["job_id"]]["source_specialization"] is True
    assert svc.store.get("test", "old")["pipeline"] != svc.store.get("test", "new")["pipeline"]
    assert (
        resolve_specialization(
            settings.models, Options(extended_vocabulary="off")
        ).source_specialization
        is False
    )
    assert (
        resolve_specialization(settings.models, Options(objects=False)).source_specialization
        is False
    )
    with pytest.raises(ValueError):
        Options(extended_vocabulary="off", source_specialization=True)


def test_old_queued_job_keeps_legacy_source_policy(tmp_path):
    class Capture(FixtureEngine):
        seen = None

        def analyze(self, path, suffix, options):
            self.seen = options
            return super().analyze(path, suffix, options)

    settings = Settings(
        data=tmp_path / "data",
        models=tmp_path / "models",
        tokens={"test": "x" * 32},
        max_upload=2000,
    )
    manifest(settings.models, "open_vocabulary")
    manifest(settings.models, "open_vocabulary_owl")
    eng = Capture()
    svc = VisualService(settings, eng)
    out = svc.submit("test", "old", io.BytesIO(png()), "x.png")
    with svc.store.connect(write=True) as c:
        old = json.loads(
            c.execute("SELECT options FROM jobs WHERE id=?", (out["job_id"],)).fetchone()[0]
        )
        old.pop("source_specialization")
        c.execute("UPDATE jobs SET options=? WHERE id=?", (json.dumps(old), out["job_id"]))
    svc.process(svc.store.claim())
    assert eng.seen.source_specialization is False


def test_frozen_specialization_missing_weights_fails_explicitly(tmp_path):
    eng = Engine(Settings(models=tmp_path, tokens={"test": "x" * 32}))
    with pytest.raises(RuntimeError, match="Frozen source specialization"):
        eng._analyze_image(Image.new("RGB", (32, 32)), Options(source_specialization=True))


def test_legacy_explicit_diagnostic_options_keep_baseline(tmp_path):
    manifest(tmp_path, "open_vocabulary")
    manifest(tmp_path, "open_vocabulary_owl")
    for options in (
        Options(detector="detector_fast"),
        Options(extended_threshold=0.35),
        Options(extended_budget=6),
    ):
        assert resolve_specialization(tmp_path, options).source_specialization is False


def test_trusted_actual_pair_contract_is_not_an_api(tmp_path, monkeypatch):
    manifest(tmp_path, "open_vocabulary")
    manifest(tmp_path, "open_vocabulary_owl")
    engine = Engine(Settings(models=tmp_path, tokens={"test": "x" * 32}))
    a = row("object.animal.dog", 0.7)
    b = row("object.nature.tree", 0.5, "owl")

    def analyze(image, options, report_stage=None, region_sink=None, baseline_sink=None):
        assert options.source_specialization is True and baseline_sink is not None
        baseline_sink.append(a)
        return [a, b], None, None, {"source_specialization": {"extra_stage_seconds": 0.1}}

    monkeypatch.setattr(engine, "_analyze_image", analyze)
    old, new, detail, elapsed = engine.evaluate_paired_image(Image.new("RGB", (32, 32)), Options())
    assert (
        old == [a]
        and new == [a, b]
        and elapsed >= 0
        and detail["source_specialization"]["extra_stage_seconds"] == 0.1
    )
    with pytest.raises(ValueError):
        engine.evaluate_paired_image(
            Image.new("RGB", (32, 32)), Options(source_specialization=False)
        )
