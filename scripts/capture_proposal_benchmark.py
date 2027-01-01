"""Capture the genuine research-card view from a loopback-only demo deployment."""

import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chromium", type=Path)
    p.add_argument("--web-url", default="http://127.0.0.1:8501")
    p.add_argument(
        "--output", type=Path, default=Path("docs/assets/screenshots/proposal-verifier.jpg")
    )
    args = p.parse_args()
    url = urlsplit(args.web_url)
    if (
        url.scheme not in ("http", "https")
        or url.hostname not in ("localhost", "127.0.0.1", "::1")
        or url.username
        or url.password
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        raise ValueError("Use an isolated loopback-only demo frontend")
    token = os.environ.get("VISUAL_SCREENSHOT_TOKEN")
    if not token:
        raise ValueError("Set the isolated demo token")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=str(args.chromium.resolve()) if args.chromium else None,
            args=["--disable-dev-shm-usage"],
        )
        page = browser.new_page(viewport={"width": 1550, "height": 1450}, device_scale_factor=1)
        page.goto(args.web_url, wait_until="networkidle")
        page.get_by_label("API token").fill(token)
        page.get_by_role("button", name="Connect").click()
        page.get_by_text("Accuracy evaluation", exact=True).click(timeout=15000)
        page.get_by_role(
            "heading", name="Supervised real-proposal verification — research"
        ).wait_for(timeout=15000)
        expect(page.get_by_text("Raw RT-DETR baseline", exact=True).first).to_be_visible()
        expect(page.get_by_text("Learned proposal verifier", exact=True).first).to_be_visible()
        expect(
            page.get_by_text("Production recognition is unchanged", exact=False).first
        ).to_be_visible()
        expect(page.get_by_text("Geometry-only oracle ceiling", exact=True)).to_be_visible()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(args.output), type="jpeg", quality=90, animations="disabled")
        browser.close()


if __name__ == "__main__":
    main()
