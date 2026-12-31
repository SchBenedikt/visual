"""Capture the actual measured benchmark UI from a loopback-only demo deployment."""

import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", type=Path)
    parser.add_argument("--web-url", default="http://127.0.0.1:8501")
    parser.add_argument(
        "--output", type=Path, default=Path("docs/assets/screenshots/product-benchmark.jpg")
    )
    args = parser.parse_args()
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
        raise ValueError("Set the isolated demo tenant's VISUAL_SCREENSHOT_TOKEN")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=str(args.chromium.resolve()) if args.chromium else None,
            args=["--disable-dev-shm-usage"],
        )
        page = browser.new_page(viewport={"width": 1550, "height": 1250}, device_scale_factor=1)
        page.goto(args.web_url, wait_until="networkidle")
        page.get_by_label("API token").fill(token)
        page.get_by_role("button", name="Connect").click()
        page.get_by_text("Accuracy evaluation", exact=True).click(timeout=15000)
        page.get_by_role("heading", name="Independent paired COCO evaluation").wait_for(
            timeout=15000
        )
        page.get_by_text("Development goals:", exact=False).first.wait_for(timeout=15000)
        expect(page.get_by_text("Top categories", exact=True)).to_have_count(0)
        expect(
            page.get_by_role("heading", name="Display-only visibility evaluation")
        ).to_have_count(1)
        expect(page.get_by_text("Previous detector", exact=True)).to_be_visible()
        expect(page.get_by_text("Small", exact=True)).to_be_visible()
        expect(page.get_by_text("70.1%", exact=True).first).to_be_visible()
        expect(page.get_by_text("69.1%", exact=True).first).to_be_visible()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(args.output), type="jpeg", quality=88, animations="disabled")
        browser.close()


if __name__ == "__main__":
    main()
