import numpy as np

from visual_core.rf_corroboration_research import (
    FEATURES,
    RF_SOURCE,
    eligible,
    feature,
    independent_support,
    promote,
)
from visual_core.taxonomy import object_id
from visual_web.visualization import default_visible


def row(label, score=0.6, box=None, **extra):
    return {
        "category": object_id(label),
        "kind": "object",
        "score": score,
        "score_type": "detector_score",
        "source": "global",
        "model": "PekingU/rtdetr_r50vd",
        "box": box or [0.2, 0.2, 0.4, 0.4],
        "uncertain": True,
        "evidence_level": "not_assessed",
        **extra,
    }


def test_exact_region_corroboration_no_new_geometry_native_uncertainty_remains():
    p = row("person")
    w = row("person", 0.71, [0.21, 0.2, 0.4, 0.41])
    other = row("dog", 0.93, [0.5, 0.5, 0.9, 0.9])
    before = [p, other]
    result = promote(before, [w], {"kind": "direct", "threshold": 0.60})
    assert len(result) == 2 and len(before) == 2
    for a, b in zip(before, result, strict=True):
        assert all(
            a[k] == b[k]
            for k in ("category", "score", "box", "score_type", "uncertain", "kind")
        )
    assert not default_visible(before[0]) and default_visible(result[0])
    assert RF_SOURCE in result[0]["supporting_models"]
    assert result[0]["experimental_rf_corroboration"]["witness"]["box"] == w["box"]
    assert "experimental_rf_corroboration" not in before[0]
    assert result[1] == before[1]
    # A distant RF-only high-score object is never added.
    assert promote(
        [p],
        [row("car", 0.99, [0.6, 0.6, 0.9, 0.9])],
        {"kind": "direct", "threshold": 0.40},
    ) == [p]


def test_conflicts_and_edge_fragments_never_promoted_by_same_score_correspondence():
    witness = row("chair", 0.95)
    for p in (
        row("chair", edge_truncated=True),
        row("chair", competing_labels=[{}]),
        row("chair", evidence_level="contradicted"),
        row("chair", crop_evidence={"raw_similarity_margin": -0.1}),
    ):
        assert independent_support(p, [witness]) is None
    assert independent_support(row("chair"), [witness, row("dog", 0.98)]) is None
    assert (
        independent_support(row("chair"), [row("chair", 0.95, [0.7, 0.7, 0.9, 0.9])])
        is None
    )


def test_independent_support_is_required_even_for_high_classifier_rank():
    p = row("person")
    # No person or identity embedding input. Missing semantic margin is explicit.
    feats = feature(p, [])
    assert feats.shape == (len(FEATURES),)
    assert feats[FEATURES.index("person")] == 1
    assert feats[FEATURES.index("has_crop_margin")] == 0
    head = {
        "mu": np.zeros(len(FEATURES)),
        "scale": np.ones(len(FEATURES)),
        "coef": np.r_[np.zeros(len(FEATURES)), 8.0],
    }
    assert promote([p], [], {"kind": "learned", "threshold": 0.90}, head) == [p]
    assert default_visible(
        promote(
            [p], [row("person", 0.85)], {"kind": "learned", "threshold": 0.90}, head
        )[0]
    )
    assert not eligible(row("person", 0.95))
