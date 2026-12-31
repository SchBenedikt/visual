"""Synthetic UI rendering contracts only; no model inference or private media."""

import io

import pytest
from PIL import Image

from visual_web.visualization import (
    evidence_label,
    mask_on_preview,
    strong_model_only,
    supported_or_legacy,
    valid_normalized_box,
)


def preview():
    out = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(out, "JPEG")
    return out.getvalue()


def test_exact_row_major_mask_overlay():
    # The upper half is background and lower half is foreground.
    output = mask_on_preview(preview(), {"width": 40, "height": 20, "counts": [400, 400]})
    with Image.open(io.BytesIO(output)) as image:
        assert image.size == (40, 20)
        assert min(image.getpixel((20, 2))) > 240
        red, green, blue = image.getpixel((20, 17))
        assert green > red + 50 and green > blue


@pytest.mark.parametrize(
    "mask",
    [
        {"width": 41, "height": 20, "counts": [400, 420]},
        {"width": 1000000, "height": 20, "counts": [2]},
        {"width": 40, "height": 20, "counts": [800]},
        {"width": 40, "height": 20, "counts": [400, 401]},
        {"width": 40, "height": 20, "counts": [400, -1, 401]},
        {"width": 40, "height": 20, "counts": [400.5, 399.5]},
        {"width": 40, "height": 20, "counts": [0, 0, 400, 400]},
    ],
)
def test_mask_rejects_bad_dimensions_or_runs(mask):
    with pytest.raises(ValueError):
        mask_on_preview(preview(), mask)


def test_evidence_is_not_probability_and_legacy_visible():
    row = {"box": [0.1, 0.1, 0.4, 0.5], "score": 0.4}
    assert supported_or_legacy(row)
    assert "Legacy evidence" in evidence_label(row)
    for level in ("candidate", "contradicted", "not_assessed"):
        assert not supported_or_legacy(dict(row, evidence_level=level))
    for level in ("cross_detector", "crop_supported"):
        assert supported_or_legacy(dict(row, evidence_level=level))
    label = evidence_label(
        dict(row, evidence_level="crop_supported", crop_evidence={"raw_similarity_margin": 0.05})
    )
    assert "raw crop margin 0.050" in label
    assert "%" not in label


def test_invalid_boxes_never_become_region_overlays():
    assert valid_normalized_box([0.1, 0.1, 0.8, 0.8])
    for box in ([float("nan"), 0, 1, 1], [0, 0, 1, 2], [0, 0, 0, 1], [False, 0, 1, 1], None):
        assert not valid_normalized_box(box)


def test_object_workflow_uses_actual_regions_and_generation():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    script = """
import base64
import io
from PIL import Image
import streamlit as st
from visual_web.object_ui import object_intelligence
buffer = io.BytesIO()
Image.new("RGB", (40, 20), "white").save(buffer, "JPEG")
preview = buffer.getvalue()
mask = {"width":40,"height":20,"counts":[400,400],"source":"retained_preview","quality":0.8}
base = {"box":[0.1,0.1,0.9,0.9],"timestamp":None,"score":0.4,"has_embedding":True,"mask":None}
class API:
    def get(self, path):
        assert path == "media/photo/object-intelligence"
        return {"generation":"g1", "objects":[dict(base,seq=7,category="object.animal.dog",evidence_level="cross_detector"),dict(base,seq=9,category="object.animal.cat",evidence_level="contradicted")],"relations":[{"subject_seq":7,"predicate":"left_of","object_seq":9}],"captions":[{"timestamp":None,"text":"Possible animals","proposals":["dog"],"model":"test"}]}
    def post(self, path, *, json):
        st.session_state["called"] = [path,json]
        if path.endswith("segments/7"):
            return {"mask":mask}
        return {"results":[{"id":"other","seq":4,"category":"object.animal.dog","box":[0.1,0.1,0.9,0.9],"timestamp":None,"score":0.7,"preview":base64.b64encode(preview).decode()}]}
show = st.checkbox("Show all candidates")
object_intelligence(API(), "photo", preview, key="test", first_timestamp=None, show_candidates=show)
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    assert len(at.selectbox[0].options) == 1
    assert "Dog" in at.selectbox[0].options[0]
    at.button(key="test_intelligence_g1_7_segment").click().run()
    assert not at.exception
    assert at.session_state["called"] == ["media/photo/segments/7", {"generation": "g1"}]
    assert any("Actual SAM 2 mask" in x.value for x in at.markdown)
    at.button(key="test_intelligence_g1_7_similar").click().run()
    assert not at.exception
    assert at.session_state["called"] == [
        "search/objects",
        {"media_id": "photo", "seq": 7, "generation": "g1", "limit": 12, "category_only": True},
    ]
    assert any("Highlighted matching object region" in x.value for x in at.markdown)
    at.checkbox[0].check().run()
    assert len(at.selectbox[0].options) == 2


def test_strong_primary_is_separate_from_independent_evidence():
    row = {
        "box": [0, 0, 1, 1],
        "score": 0.9,
        "score_type": "detector_score",
        "evidence_level": "candidate",
    }
    assert strong_model_only(row) and not supported_or_legacy(row)
    assert "not independently corroborated" in evidence_label(row)
    assert not strong_model_only(dict(row, evidence_level="contradicted"))
    assert not strong_model_only(dict(row, score_type="open_vocabulary_raw_score"))
    assert not strong_model_only(dict(row, competing_labels=[{"category": "object.animal.cat"}]))


def test_default_overlay_keeps_strong_primary_without_promoting_ambiguous_boxes():
    from visual_web.visualization import provisional_box, visible_localized

    strong = {
        "box": [0, 0, 1, 1],
        "score": 0.9,
        "score_type": "detector_score",
        "evidence_level": "candidate",
    }
    supported = dict(strong, evidence_level="cross_detector")
    weak = dict(strong, score=0.4)
    contradicted = dict(strong, evidence_level="contradicted")
    crop_disagrees = dict(strong, crop_evidence={"raw_similarity_margin": -0.09})
    conflict = dict(strong, competing_labels=[{"category": "object.other.cat"}])
    invalid = dict(strong, box=None)
    rows = [supported, strong, weak, contradicted, crop_disagrees, conflict, invalid]
    assert visible_localized(rows) == [supported, strong]
    assert visible_localized(rows, True) == rows[:-1]
    assert not provisional_box(supported)
    assert provisional_box(strong)
    assert "not independently corroborated" in evidence_label(strong)
