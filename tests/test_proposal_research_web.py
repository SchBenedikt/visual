"""Research UI must report actual isolated benchmark data, not production quality."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.summarize_proposal_verifier import summarize_proposals


def test_actual_proposal_research_card_is_derived_from_archived_results():
    report = Path("visual_web/reports/proposal-verifier.json")
    if not report.is_file():
        pytest.skip("Research report has not yet been packaged in this checkout")
    expected = summarize_proposals(Path("docs/benchmarks"))
    assert expected == json.loads(report.read_text())
    assert expected["images"]["test"] == 90
    assert len(expected["rows"]) >= 2
    assert expected["ceiling"]["class_aware_matches"] <= expected["ceiling"]["geometric_matches"]
    assert expected["rows"][0]["gt"] == expected["ceiling"]["gt"]


def test_research_summary_refuses_mismatched_pair_archive(tmp_path):
    (tmp_path / "proposal-verifier-report.json").write_text("{}")
    (tmp_path / "proposal-verifier-paired-analysis.json").write_text(
        json.dumps({"report_sha256": "invalid"})
    )
    with pytest.raises(ValueError, match="does not match"):
        summarize_proposals(tmp_path)


def test_research_card_real_widgets_and_unchanged_production_claim(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    packaged = Path("visual_web/reports/proposal-verifier.json")
    if not packaged.is_file():
        pytest.skip("Research report has not yet been packaged in this checkout")
    raw = packaged.read_bytes()
    report = json.loads(raw)
    fixture = tmp_path / "card.json"
    fixture.write_bytes(raw)
    app = f"""from pathlib import Path
from visual_web.benchmark_ui import proposal_research_card
proposal_research_card(Path({str(fixture)!r}))
"""
    at = AppTest.from_string(app).run()
    assert not at.exception
    assert any("Supervised real-proposal verification" in x.value for x in at.subheader)
    assert any("Production recognition is unchanged" in x.value for x in [*at.warning, *at.info])
    assert any("96% development goals are not demonstrated" in x.value for x in at.caption)
    assert {m.label for m in at.metric} == {
        "Geometry-only oracle ceiling",
        "Same-class oracle ceiling",
    }
    assert hashlib.sha256(fixture.read_bytes()).digest() == hashlib.sha256(raw).digest()
    assert any(report["rows"][0]["label"] in row.value for row in at.markdown)
    performance = AppTest.from_string(app.replace("))", "), performance=True)")).run()
    assert not performance.exception
    assert any(m.label == "Peak process RSS" for m in performance.metric)
