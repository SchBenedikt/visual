import io

import pytest
from PIL import Image

from visual_web.client import backend_url
from visual_web.visualization import boxes_on_preview, inline_image


def test_private_preview_markup_uses_inline_data_and_escaped_alt():
    out = io.BytesIO()
    Image.new("RGB", (200, 100), "white").save(out, "JPEG")
    result = boxes_on_preview(
        out.getvalue(),
        [{"category": "object.animal.dog", "box": [0.1, 0.1, 0.4, 0.4], "score": 0.9}],
    )
    img = Image.open(io.BytesIO(result))
    assert img.size == (200, 100)
    assert img.getpixel((20, 10)) != (255, 255, 255)
    markup = inline_image(result, '"><script>alert(1)</script>')
    assert "data:image/jpeg;base64," in markup
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup


def test_backend_configuration_rejects_credentials_and_paths(monkeypatch):
    for url in (
        "http://user:secret@backend",
        "http://backend/private",
        "ftp://backend",
        "http://backend?q=x",
    ):
        monkeypatch.setenv("VISUAL_WEB_API_URL", url)
        with pytest.raises(ValueError):
            backend_url()
    monkeypatch.setenv("VISUAL_WEB_API_URL", "http://visual:8080")
    assert backend_url() == "http://visual:8080"


def test_streamlit_login_gate():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("../visual_web/app.py").run()
    assert not at.exception
    assert any(x.value == "Visual" for x in at.title)
    assert any(x.label == "API token" for x in at.text_input)

    assert not any("Language" in x.label for x in at.selectbox)
