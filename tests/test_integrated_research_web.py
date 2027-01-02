import json
from pathlib import Path

import pytest

from scripts.summarize_integrated_multiview import summarize


def test_integrated_card_is_derived_from_exact_archive():
    report = Path("visual_web/reports/integrated-multiview.json")
    expected = summarize(Path("docs/benchmarks/integrated-multiview"))
    assert expected == json.loads(report.read_text())
    assert expected["images"] == {"validation": 16, "test": 24}
    assert set(expected["views"]) == {"emitted", "default_visible"}


def test_integrated_card_renders_both_views_and_limits():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path("visual_web/reports/integrated-multiview.json").resolve()
    app = f"""from pathlib import Path
from visual_web.benchmark_ui import integrated_research_card
integrated_research_card(Path({str(path)!r}))
"""
    at = AppTest.from_string(app).run()
    assert not at.exception
    assert any("Actual Engine integration" in x.value for x in at.subheader)
    assert any("production recognition is unchanged" in x.value for x in [*at.warning, *at.info])
    assert any("full-hybrid recognition is not measured" in x.value for x in at.caption)
    assert any("Current default overlay policy" in x.value for x in at.markdown)
    assert any("All emitted localized COCO rows" in x.value for x in at.markdown)
    perf = AppTest.from_string(app.replace("))", "), performance=True)")).run()
    assert not perf.exception
    assert any(m.label == "Peak shared process RSS" for m in perf.metric)
