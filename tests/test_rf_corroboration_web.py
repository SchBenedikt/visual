import json
from pathlib import Path

import pytest

from scripts.summarize_rf_corroboration import summarize


def test_rf_corroboration_card_is_exactly_derived_from_archived_results():
    report = Path("visual_web/reports/rf-corroboration.json")
    actual = summarize(Path("docs/benchmarks/rf-corroboration"))
    assert actual == json.loads(report.read_text())
    assert actual["images"] == {"train": 32, "validation": 16, "test": 24}
    assert {r["key"] for r in actual["rows"]} == {
        "baseline",
        "candidate",
        "direct",
        "learned",
        "raw_control",
    }


def test_actual_rf_card_widgets_and_research_limits():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path("visual_web/reports/rf-corroboration.json").resolve()
    app = f"""from pathlib import Path
from visual_web.benchmark_ui import rf_corroboration_card
rf_corroboration_card(Path({str(path)!r}))
"""
    at = AppTest.from_string(app).run()
    assert not at.exception
    assert any("Independent RF corroboration" in x.value for x in at.subheader)
    assert any(
        "production recognition is unchanged" in x.value.lower() for x in [*at.warning, *at.info]
    )
    assert any("Optional full-hybrid stages not measured" in x.value for x in at.caption)
    assert any("Raw threshold diagnostic" in x.value for x in at.markdown)
    perf = AppTest.from_string(app.replace("))", "), performance=True)")).run()
    assert not perf.exception
    assert any(m.label == "Peak shared process RSS" for m in perf.metric)
