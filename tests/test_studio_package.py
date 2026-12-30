"""Boot the exact release archive in Chromium without contacting any services."""

import os
import tarfile
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import expect, sync_playwright


@pytest.mark.skipif(not os.getenv("STUDIO_PACKAGE"), reason="requires Studio archive")
def test_packaged_admin(tmp_path):
    with tarfile.open(os.environ["STUDIO_PACKAGE"]) as bundle:
        assert all(
            (m.name == "_shell.html" or Path(m.name).parts[0] == "assets")
            and (m.isfile() or m.isdir())
            for m in bundle
        )
        bundle.extractall(tmp_path, filter="data")

    # The standalone release must carry the same artwork as the classic UI.
    brand = Path(__file__).resolve().parents[1] / "web/static/brand"
    for name in (
        "wordmark-header.svg",
        "favicon.svg",
        "favicon.ico",
        "apple-touch-icon.png",
    ):
        original = brand / name
        (asset,) = (tmp_path / "assets").glob(f"{original.stem}-*{original.suffix}")
        assert asset.read_bytes() == original.read_bytes()

    event = {"event_key": "2026test", "event_name": "Test", "teams": {}, "matches": []}
    failed = []

    def serve(route):
        url = urlsplit(route.request.url)
        path = url.path
        if url.netloc == "studio.test" and route.request.method == "GET":
            if path == "/admin":
                return route.fulfill(path=tmp_path / "_shell.html")
            if path.startswith("/assets/"):
                file = (tmp_path / path.lstrip("/")).resolve()
                if file.is_relative_to(tmp_path / "assets") and file.is_file():
                    return route.fulfill(path=file)
            if path == "/api/event/current":
                return route.fulfill(json=event)
            if path == "/api/cloud/watch":
                return route.fulfill(json={"enabled": False})
            if path.startswith("/api/"):
                return route.fulfill(status=503, json={"detail": "offline"})
        failed.append(path)
        route.abort()

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(service_workers="block", color_scheme="dark")
        page.on("pageerror", lambda error: failed.append(str(error)))
        page.route("**/*", serve)
        page.goto("http://studio.test/admin")
        expect(page.get_by_role("heading", name="Event watch")).to_be_visible()
        logo = page.get_by_role("img", name="Parallax")
        expect(logo).to_be_visible()
        logo.evaluate("img => img.decode()")
        toggle = page.get_by_role("button", name="Dark mode")
        root = page.locator("html")
        expect(toggle).to_have_attribute("aria-pressed", "true")
        expect(root).to_have_attribute("data-mantine-color-scheme", "dark")
        toggle.press("Space")
        page.reload()
        expect(toggle).to_have_attribute("aria-pressed", "false")
        expect(root).to_have_attribute("data-mantine-color-scheme", "light")
        page.emulate_media(color_scheme="light")
        toggle.click()
        page.reload()
        expect(toggle).to_have_attribute("aria-pressed", "true")
        expect(root).to_have_attribute("data-mantine-color-scheme", "dark")
        assert not failed
        browser.close()
