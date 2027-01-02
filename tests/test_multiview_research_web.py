import json
from pathlib import Path

import pytest

from scripts.summarize_multiview_admission import summarize


def test_research_report_is_derived_from_exact_archive():
    report = Path("visual_web/reports/multiview-admission.json")
    expected = summarize(Path("docs/benchmarks/multiview-admission"))
    assert expected == json.loads(report.read_text())
    assert expected["images"] == {"train": 64, "validation": 24, "test": 40}
    assert len(expected["rows"]) == 3
    assert (
        expected["ceilings"]["candidate_raw"]["class_aware_recall_ceiling"]
        <= expected["ceilings"]["candidate_raw"]["geometric_recall_ceiling"]
    )


def test_research_card_real_widgets_and_unchanged_production_claim():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path("visual_web/reports/multiview-admission.json").resolve()
    app = f"""from pathlib import Path
from visual_web.benchmark_ui import multiview_research_card
multiview_research_card(Path({str(path)!r}))
"""
    at = AppTest.from_string(app).run()
    assert not at.exception
    assert any("Learned multiview" in x.value for x in at.subheader)
    assert any("Production recognition is unchanged" in x.value for x in [*at.warning, *at.info])
    assert any("Universal 90–99% accuracy is not demonstrated" in x.value for x in at.caption)
    assert any("Raw threshold control" in row.value for row in at.markdown)
    perf = AppTest.from_string(app.replace("))", "), performance=True)")).run()
    assert not perf.exception
    assert any(m.label == "Peak process RSS" for m in perf.metric)
