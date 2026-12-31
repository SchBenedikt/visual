"""Synthetic UI contracts; never claim model accuracy from these tests."""

import pytest

from visual_web.visualization import diagnostic_proposals, raw_score_label


def test_owl_score_and_objectness_are_separate_raw_values():
    p = {"score_type": "owlv2_raw_score", "score": 0.41, "objectness_raw": 0.85}
    assert raw_score_label(p) == "OWLv2 class raw 0.41 · raw objectness 0.85"
    assert raw_score_label(dict(p, score=float("nan"))) == "Score unavailable"
    assert raw_score_label(dict(p, objectness_raw=None)) == "OWLv2 class raw 0.41"


def test_alternate_overlay_uses_only_valid_actual_boxes():
    good = {"category": "object.art.mural", "box": [0.1, 0.1, 0.9, 0.9], "score": 0.3}
    rows = diagnostic_proposals(
        {
            "alternate_proposals": [
                good,
                dict(good, box=None),
                dict(good, box=[0, 0, 0, 1]),
                dict(good, category="object.other.person"),
                dict(good, score=float("nan")),
            ]
        }
    )
    assert rows == [dict(good, uncertain=True)]
    assert "uncertain" not in good
    assert not diagnostic_proposals({})


def test_source_policy_no_modes_and_legacy_compatibility():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string("""
from visual_web.settings_ui import source_policy
source_policy({})
source_policy({"available":True,"closed_source":"baseline RT-DETR/DINO","broad_source":"google/owlv2","novel_closed_enabled":False})
""").run()
    assert not at.exception
    assert any("Automatic source specialization: available" in x.value for x in at.caption)
    assert any("not emitted" in x.value for x in at.caption)
    assert not at.selectbox


def test_source_diagnostic_overlay_is_opt_in():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string("""
import io
from PIL import Image
from visual_web.app import source_diagnostics
out = io.BytesIO()
Image.new("RGB", (40, 20), "white").save(out, "JPEG")
source_diagnostics({"source_specialization":{"status":"applied","closed_baseline_count":4,"broad_alternative_count":3,"novel_closed_enabled":False,"alternate_proposal_count":1,"alternate_proposals":[{"category":"object.art.mural","box":[0.1,0.2,0.8,0.9],"score":0.4,"score_type":"owlv2_raw_score","objectness_raw":0.9}]}},out.getvalue(),key="synthetic")
""").run()
    assert not at.exception
    assert not any(
        "Actual unselected alternate-source diagnostic boxes" in x.value for x in at.markdown
    )
    at.checkbox(key="synthetic_alternate_boxes").check().run()
    assert not at.exception
    assert any(
        "Actual unselected alternate-source diagnostic boxes" in x.value for x in at.markdown
    )
