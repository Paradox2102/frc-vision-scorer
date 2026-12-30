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

    event = dict(event_key="2026test", event_name="Test", teams={}, matches=[])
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
        page = browser.new_page(service_workers="block")
        page.on("pageerror", lambda error: failed.append(str(error)))
        page.route("**/*", serve)
        page.goto("http://studio.test/admin")
        expect(page.get_by_role("heading", name="Event watch")).to_be_visible()
        assert not failed
        browser.close()
