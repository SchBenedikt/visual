"""Capture authentic Streamlit screens using the public AI-generated demo photo.

Run backend, frontend and model download first; use a fresh demo tenant and
VISUAL_SCREENSHOT_TOKEN. Never run this script against a personal library.
"""

import argparse
import os
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--output", type=Path, default=Path("docs/assets/screenshots"))
    parser.add_argument("--sample", type=Path, default=Path("docs/assets/demo/park.jpg"))
    parser.add_argument("--chromium", default=None)
    args = parser.parse_args()
    token = os.environ["VISUAL_SCREENSHOT_TOKEN"]
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=args.chromium, headless=True, args=["--no-sandbox"]
        )
        page = browser.new_page(viewport={"width": 1500, "height": 1080}, device_scale_factor=1)
        page.goto(args.url, wait_until="domcontentloaded")
        page.get_by_label("API token", exact=True).fill(token)
        page.get_by_role("button", name="Connect", exact=True).click()
        page.get_by_role("heading", name="Overview", exact=True).wait_for(timeout=30000)
        page.get_by_text("Image analysis", exact=True).click()
        page.locator('input[type="file"]').set_input_files(str(args.sample))
        page.get_by_label("Compare Fast and Maximum").focus()
        page.keyboard.press("Space")
        page.wait_for_timeout(500)
        page.get_by_role("button", name="Analyze", exact=True).click()
        page.get_by_role("button", name="Refresh processing", exact=True).wait_for(timeout=30000)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            page.get_by_role("button", name="Refresh processing", exact=True).click()
            page.wait_for_timeout(2000)
            if page.locator('img[alt="Actual annotated result"]').count() >= 2:
                break
        assert page.locator('img[alt="Actual annotated result"]').count() >= 2, (
            "Both real recognition results required"
        )
        page.locator('img[alt="Actual annotated result"]').first.scroll_into_view_if_needed()
        page.wait_for_timeout(500)
        page.screenshot(path=str(args.output / "profile-comparison.jpg"), type="jpeg", quality=88)
        page.get_by_text("Media library", exact=True).click()
        page.get_by_role("heading", name="Media library", exact=True).wait_for()
        page.get_by_role("heading", name="Media library", exact=True).scroll_into_view_if_needed()
        page.wait_for_timeout(1200)
        page.screenshot(path=str(args.output / "media-library.jpg"), type="jpeg", quality=88)
        page.locator('img[alt="Actual annotated result"]').first.scroll_into_view_if_needed()
        page.wait_for_timeout(500)
        page.screenshot(
            path=str(args.output / "recognition-inspector.jpg"), type="jpeg", quality=88
        )
        page.get_by_text("Overview", exact=True).click()
        page.get_by_role("heading", name="Overview", exact=True).wait_for()
        page.get_by_role("heading", name="Overview", exact=True).scroll_into_view_if_needed()
        page.wait_for_timeout(1500)
        page.screenshot(path=str(args.output / "dashboard.jpg"), type="jpeg", quality=88)
        page.get_by_text("Semantic search", exact=True).click()
        page.get_by_role("heading", name="Semantic search", exact=True).wait_for()
        page.get_by_label("Search phrase", exact=True).fill("a bicycle by a park bench")
        page.get_by_label("Search phrase", exact=True).press("Tab")
        page.wait_for_timeout(600)
        page.get_by_role("button", name="Search", exact=True).click()
        page.get_by_text("Mode: exact", exact=True).wait_for(timeout=60000)
        page.wait_for_timeout(1000)
        page.screenshot(path=str(args.output / "semantic-search.jpg"), type="jpeg", quality=88)
        page.get_by_text("Processing queue", exact=True).click()
        page.get_by_role("heading", name="Processing queue", exact=True).wait_for()
        page.get_by_role(
            "heading", name="Processing queue", exact=True
        ).scroll_into_view_if_needed()
        page.get_by_role("button", name="First page", exact=True).wait_for()
        page.wait_for_timeout(1200)
        page.screenshot(path=str(args.output / "processing-queue.jpg"), type="jpeg", quality=88)
        browser.close()


if __name__ == "__main__":
    main()
