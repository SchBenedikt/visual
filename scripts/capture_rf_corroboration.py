"""Capture the actual local Visual benchmark card without accessing a production tenant."""

import argparse
import os
from pathlib import Path
from urllib.parse import urlsplit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chromium", type=Path)
    p.add_argument("--web-url", default="http://127.0.0.1:8501")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    u = urlsplit(args.web_url)
    if (
        u.scheme not in ("http", "https")
        or u.hostname not in ("127.0.0.1", "localhost", "::1")
        or u.username
        or u.password
        or u.path not in ("", "/")
        or u.query
        or u.fragment
    ):
        raise ValueError("Isolated loopback demo required")
    token = os.environ.get("VISUAL_SCREENSHOT_TOKEN")
    if not token:
        raise ValueError("Missing isolated demo token")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=str(args.chromium.resolve()) if args.chromium else None,
            args=["--disable-dev-shm-usage"],
        )
        page = browser.new_page(viewport={"width": 1550, "height": 1450}, device_scale_factor=1)
        page.goto(args.web_url, wait_until="networkidle")
        page.get_by_label("API token").fill(token)
        page.get_by_role("button", name="Connect").click()
        page.get_by_text("Accuracy evaluation", exact=True).click(timeout=15000)
        page.get_by_role("heading", name="Independent RF corroboration — research").wait_for(
            timeout=15000
        )
        expect(page.get_by_text("Raw threshold diagnostic", exact=True).first).to_be_visible()
        expect(
            page.get_by_text("production recognition is unchanged", exact=False).first
        ).to_be_visible()
        expect(
            page.get_by_text("Universal 90–99% accuracy has not been demonstrated", exact=False).first
        ).to_be_visible()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(args.output), type="jpeg", quality=90, animations="disabled")
        browser.close()


if __name__ == "__main__":
    main()
