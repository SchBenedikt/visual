"""Optional real-browser integration smoke test with a deterministic test-only engine.

This does not validate recognition accuracy or download models. Use the
repository's dev/web extras plus Playwright and an installed browser.
"""

import argparse
import base64
import csv
import io
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen


def fixture_server(port):
    """Reuse the existing recognition fixture, never a production engine."""
    import uvicorn

    sys.path.insert(0, str(Path("tests").resolve()))
    from test_core import FixtureEngine

    from visual_core.config import Settings
    from visual_core.media import image_rgb, thumbnail_jpeg
    from visual_service.http_api import create_app
    from visual_service.service import VisualService

    class BrowserFixture(FixtureEngine):
        def analyze(self, path, suffix, options):
            result = super().analyze(path, suffix, options)
            if options.retain_preview:
                result["preview"] = thumbnail_jpeg(image_rgb(path.read_bytes(), 10000))
            return result

    data = Path(os.environ["VISUAL_PRODUCT_TEST_DIR"])
    settings = Settings(
        data=data / "data",
        models=data / "models",
        tokens={"demo": os.environ["VISUAL_PRODUCT_TEST_TOKEN"]},
        max_batch=3,
        poll=0.01,
    )
    uvicorn.run(
        create_app(settings, VisualService(settings, BrowserFixture())),
        host="127.0.0.1",
        port=port,
    )


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_http(url):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("Demo service did not become healthy")


def check_browser(url, token, chromium):
    from PIL import Image
    from playwright.sync_api import expect, sync_playwright

    def item(name, color):
        output = io.BytesIO()
        Image.new("RGB", (20, 20), color).save(output, "PNG")
        return {"name": name, "mimeType": "image/png", "buffer": output.getvalue()}

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=str(chromium.resolve()) if chromium else None,
            args=["--disable-dev-shm-usage"],
        )
        page = browser.new_page(viewport={"width": 1450, "height": 1080})
        page.goto(url, wait_until="networkidle")
        page.get_by_label("API token").fill(token)
        page.get_by_role("button", name="Connect").click()
        page.get_by_text("Image analysis", exact=True).click()
        page.locator('input[type="file"]').set_input_files(
            [item("fixture-a.png", "red"), item("fixture-b.png", "blue")]
        )
        page.get_by_role("button", name="Analyze", exact=True).click()
        page.get_by_text("2 of 2 selected inputs accepted.", exact=False).wait_for(timeout=15000)
        page.get_by_role("heading", name="Export analysis").wait_for(timeout=20000)
        for name, prefix in (
            ("Download JSON", "data:application/json;base64,"),
            ("Download CSV", "data:text/csv;base64,"),
            ("Download annotated preview", "data:image/jpeg;base64,"),
        ):
            href = page.get_by_role("link", name=name).get_attribute("href")
            assert href.startswith(prefix)
            data = base64.b64decode(href[len(prefix) :])
            if name == "Download JSON":
                assert json.loads(data)["state"] == "done"
            elif name == "Download CSV":
                assert (
                    list(csv.DictReader(io.StringIO(data.decode())))[0]["category"]
                    == "object.animal.dog"
                )
            else:
                assert Image.open(io.BytesIO(data)).format == "JPEG"
        page.get_by_text("Original", exact=True).click()
        expect(page.get_by_alt_text("Retained original preview")).to_be_visible(timeout=15000)
        browser.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", type=Path)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--fixture-server", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fixture_server:
        fixture_server(args.fixture_server)
        return
    backend_port, web_port = free_port(), free_port()
    while backend_port == web_port:
        web_port = free_port()
    token = secrets.token_hex(32)
    with tempfile.TemporaryDirectory(prefix="visual-product-test-") as work:
        env = dict(
            os.environ,
            VISUAL_PRODUCT_TEST_DIR=work,
            VISUAL_PRODUCT_TEST_TOKEN=token,
            VISUAL_WEB_API_URL=f"http://127.0.0.1:{backend_port}",
        )
        backend = subprocess.Popen(
            [
                str(args.python.absolute()),
                "-m",
                "scripts.check_product_browser",
                "--fixture-server",
                str(backend_port),
            ],
            env=env,
        )
        web = None
        try:
            wait_http(f"http://127.0.0.1:{backend_port}/health")
            web = subprocess.Popen(
                [
                    str(args.python.absolute()),
                    "-m",
                    "streamlit",
                    "run",
                    "visual_web/app.py",
                    "--server.address=127.0.0.1",
                    f"--server.port={web_port}",
                    "--server.headless=true",
                    "--browser.gatherUsageStats=false",
                ],
                env=env,
            )
            url = f"http://127.0.0.1:{web_port}"
            wait_http(url + "/_stcore/health")
            check_browser(url, token, args.chromium)
        finally:
            for process in (web, backend):
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    print(
        "Fixture browser check: batch, detail, three private exports and original preview passed."
    )
    print("No model accuracy was measured.")


if __name__ == "__main__":
    main()
