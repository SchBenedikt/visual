"""Actual local visual gallery browser proof with an isolated synthetic demo tenant."""

import argparse
import io
import json
import os
import time
from pathlib import Path

import httpx
from PIL import Image
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--api-url", required=True)
    parser.add_argument("--chromium", required=True)
    parser.add_argument("--sample", type=Path, default=Path("docs/assets/demo/park.jpg"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--existing-demo",
        action="store_true",
        help="Retry UI checks after synthetic seed has already completed.",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    token = os.environ["VISUAL_SCREENSHOT_TOKEN"]
    admin = os.environ.get("VISUAL_SCREENSHOT_ADMIN_TOKEN")
    payload = args.sample.read_bytes()
    with (
        sync_playwright() as pw,
        httpx.Client(
            base_url=args.api_url, headers={"Authorization": "Bearer " + token}, timeout=240
        ) as api,
    ):
        browser = pw.chromium.launch(
            executable_path=args.chromium, headless=True, args=["--no-sandbox"]
        )
        page = browser.new_page(viewport={"width": 1500, "height": 1080}, device_scale_factor=1)
        page.goto(args.url, wait_until="domcontentloaded")
        page.get_by_label("API token", exact=True).fill(token)
        page.get_by_role("button", name="Connect", exact=True).click()
        page.get_by_role("heading", name="Overview", exact=True).wait_for(timeout=30000)
        if not args.existing_demo:
            page.get_by_text("Image analysis", exact=True).click()
            page.locator('input[type="file"]').set_input_files(str(args.sample.resolve()))
            page.get_by_role("button", name="Analyze", exact=True).click()
            # Automatic same-tab result, no refresh.
            page.locator('img[alt="Actual annotated result"]').wait_for(timeout=240000)
            page.locator('img[alt="Actual annotated result"]').scroll_into_view_if_needed()
            page.screenshot(
                path=str(args.output / "analysis-raw-evidence.jpg"), type="jpeg", quality=88
            )

            config = json.dumps({"retain_preview": True, "detect_people": False})
            # Deliberately duplicate public demo data to test more than one full
            # gallery page; the backend must reuse the actually inferred result.
            for i in range(13):
                r = api.post(
                    "/api/v1/analyze",
                    files={"file": ("synthetic-demo.jpg", payload, "image/jpeg")},
                    data={"media_id": f"demo-{i:02d}", "configuration": config},
                )
                r.raise_for_status()
                assert r.json()["reused"] and r.json()["state"] == "done", r.json()
            crop = Image.open(io.BytesIO(payload)).crop((300, 550, 900, 1000))
            out = io.BytesIO()
            crop.save(out, "JPEG", quality=95)
            r = api.post(
                "/api/v1/analyze",
                files={"file": ("synthetic-cropped-demo.jpg", out.getvalue(), "image/jpeg")},
                data={"media_id": "demo-00-crop", "configuration": config},
            )
            r.raise_for_status()
            job = r.json()["job_id"]
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                status = api.get("/api/v1/jobs/" + job).json()["state"]
                if status in ("done", "failed"):
                    break
                time.sleep(0.5)
            assert status == "done"
        page.get_by_text("Objects & categories", exact=True).click()
        query = page.get_by_label("Find a category", exact=True)
        query.fill("dog")
        query.press("Enter")
        page.get_by_text("15 matching media · Page 1", exact=True).wait_for(timeout=30000)
        page.wait_for_function(
            "document.querySelectorAll('img[alt=\"Selected object preview\"]').length === 12",
            timeout=30000,
        )
        assert page.locator('img[alt="Selected object preview"]').count() == 12
        page.locator('img[alt="Selected object preview"]').first.scroll_into_view_if_needed()
        page.screenshot(
            path=str(args.output / "selected-object-gallery.jpg"), type="jpeg", quality=88
        )
        page.get_by_role("button", name="Next", exact=True).last.click()
        page.get_by_text("15 matching media · Page 2", exact=True).wait_for(timeout=30000)
        page.wait_for_function(
            "document.querySelectorAll('img[alt=\"Selected object preview\"]').length === 3",
            timeout=30000,
        )
        assert page.locator('img[alt="Selected object preview"]').count() == 3
        page.get_by_role("button", name="Open media", exact=True).first.click()
        page.get_by_role("heading", name="Media details", exact=True).wait_for(timeout=30000)
        assert page.locator('img[alt="Actual annotated result"]').count() == 1
        page.get_by_text("Settings", exact=True).click()
        page.get_by_role("heading", name="Settings", exact=True).wait_for()
        page.get_by_label("Recognize text with OCR", exact=True).focus()
        page.keyboard.press("Space")
        page.get_by_role("button", name="Save analysis defaults", exact=True).click()
        page.get_by_text("Saved for this browser session", exact=False).wait_for()
        page.screenshot(path=str(args.output / "settings-cards.jpg"), type="jpeg", quality=88)
        page.get_by_text("Image analysis", exact=True).click()
        assert page.get_by_label("OCR", exact=True).is_checked()
        page.get_by_text("Model management", exact=True).click()
        page.get_by_role("heading", name="Model management", exact=True).wait_for()
        page.screenshot(path=str(args.output / "model-cards.jpg"), type="jpeg", quality=88)
        if admin:
            field = page.get_by_label("Administrator credential", exact=True)
            field.fill(admin)
            field.press("Enter")
            page.get_by_role("button", name="Verify model files", exact=True).click(timeout=30000)
            page.get_by_text(
                "Primary object detector: pinned files verified.", exact=True
            ).wait_for(timeout=60000)
        browser.close()


if __name__ == "__main__":
    main()
