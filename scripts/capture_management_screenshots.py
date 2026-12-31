"""Actual UI and fake-camera validation. Never opens a physical webcam."""

import argparse
import os
import re
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--chromium", required=True)
    parser.add_argument(
        "--fake-camera",
        type=Path,
        required=True,
        help="Local synthetic Y4M video, not a physical camera.",
    )
    parser.add_argument("--sample", type=Path, default=Path("docs/assets/demo/park.jpg"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    token = os.environ["VISUAL_SCREENSHOT_TOKEN"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=args.chromium,
            headless=True,
            args=[
                "--no-sandbox",
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                "--use-file-for-fake-video-capture=" + str(args.fake_camera.resolve()),
            ],
        )
        context = browser.new_context(
            viewport={"width": 1500, "height": 1080}, device_scale_factor=1, permissions=["camera"]
        )
        page = context.new_page()
        page.goto(args.url, wait_until="domcontentloaded")
        page.get_by_label("API token", exact=True).fill(token)
        page.get_by_role("button", name="Connect", exact=True).click()
        page.get_by_role("heading", name="Overview", exact=True).wait_for(timeout=30000)
        page.get_by_text("Image analysis", exact=True).click()
        page.locator('input[type="file"]').set_input_files(str(args.sample.resolve()))
        page.get_by_role("button", name="Analyze", exact=True).click()
        page.get_by_text("Current stage", exact=True).wait_for(timeout=30000)
        page.get_by_text("Current stage", exact=True).scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / "processing-live.jpg"), type="jpeg", quality=88)
        # No manual refresh or tab switch. Actual queue result appears after polling.
        page.locator('img[alt="Actual annotated result"]').wait_for(timeout=240000)
        page.locator('img[alt="Actual annotated result"]').scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / "automatic-result.jpg"), type="jpeg", quality=88)
        page.get_by_text("Live camera recognition", exact=True).click()
        page.get_by_role("heading", name="Live camera recognition", exact=True).wait_for()
        assert page.get_by_role("button", name="Start camera", exact=True).is_visible()
        assert not page.get_by_role("button", name=re.compile("take photo", re.I)).count()
        page.get_by_role("button", name="Start camera", exact=True).click()
        capture = page.get_by_role("button", name=re.compile("take photo", re.I))
        capture.wait_for(timeout=30000)
        capture.click(timeout=30000)
        page.get_by_role("button", name="Recognize captured frame", exact=True).click(timeout=30000)
        page.locator('img[alt="Annotated camera snapshot"]').wait_for(timeout=240000)
        page.locator('img[alt="Annotated camera snapshot"]').scroll_into_view_if_needed()
        page.screenshot(path=str(args.output / "camera-recognition.jpg"), type="jpeg", quality=88)
        page.get_by_role("button", name="Stop camera", exact=True).click()
        page.get_by_role("button", name="Start camera", exact=True).wait_for()
        assert not page.locator('img[alt="Annotated camera snapshot"]').count()
        page.get_by_text("Index management", exact=True).click()
        page.get_by_role("heading", name="Index management", exact=True).wait_for()
        page.get_by_role("button", name="Prepare reset / show affected counts", exact=True).click()
        page.get_by_label("Type RESET INDEX to confirm", exact=True).wait_for()
        page.get_by_label("Type RESET INDEX to confirm", exact=True).scroll_into_view_if_needed()
        assert not page.get_by_role("button", name="Reset tenant index", exact=True).is_enabled()
        page.screenshot(path=str(args.output / "index-management.jpg"), type="jpeg", quality=88)
        browser.close()


if __name__ == "__main__":
    main()
