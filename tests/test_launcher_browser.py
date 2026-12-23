"""Run the real launcher and frontend with simulated hardware and releases."""

import shutil
import threading

import pytest

from launcher import reports, updates
from launcher.config import ROOT, Hardware, Store
from launcher.runtime import Runtime
from launcher.server import LauncherServer

playwright = pytest.importorskip("playwright.sync_api")


def check_preset_controls(page):
    expect = playwright.expect
    presets = page.get_by_role("table", name="SAM 3 tracking presets")
    rows = presets.locator("tbody tr:visible")
    speed = presets.get_by_role("button", name="Speed")
    speed.click()
    expect(rows.first).to_contain_text("7.17 s")
    expect(page.locator("#tables th[aria-sort]")).to_have_text("Speed")
    speed.press("Enter")
    expect(speed).to_be_focused()
    expect(rows.first).to_contain_text("37.64 s")
    expect(page.locator('#tables th[aria-sort="descending"]')).to_have_text("Speed")

    peak = presets.get_by_role("button", name="Peak MiB")
    for first in ("6018", "6166"):
        peak.click()
        expect(rows.first.locator(".selected")).to_have_text(first)
        expect(rows.last).to_contain_text("Apple M3 Max")
        expect(rows.last.locator(".selected")).to_have_text("—")

    page.get_by_role("combobox", name="Filter presets by runtime").select_option("docker")
    expect(rows.locator("th")).to_have_text(["AMD Instinct MI350 OAM", "RTX 3090"])
    expect(page.locator("#tables th[aria-sort]")).to_have_count(1)
    expect(page.locator("#tables")).to_contain_text("L40S")


def test_compare_presets_and_update_from_the_launcher(tmp_path, monkeypatch):
    # A Windows checkout may lack permission to create directory symlinks.
    shutil.copytree(ROOT / "benchmarks/results", tmp_path / "benchmarks/results")
    for path in (
        "benchmarks/concurrency.csv",
        "web/static/brand/wordmark-header.svg",
        "web/static/brand/favicon.ico",
        "docs/blog/img/hud_casnd_qm14.jpg",
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, tmp_path / path)
    store = Store(tmp_path, tmp_path / "private")
    hw = Hardware("Linux", "x86_64", "NVIDIA GeForce RTX 4090", 24564, 8, 42)
    monkeypatch.setattr(reports, "VERSION", "2026.1.0.0")
    monkeypatch.setattr(updates, "latest", lambda: "2027.1.0.0")
    monkeypatch.setattr("launcher.runtime.free_port", lambda port: True)
    installed = []

    def install(root, version):
        installed.append((root, version))
        return "Installed. Reopen the launcher."

    monkeypatch.setattr(updates, "install", install)
    expect = playwright.expect
    runtime = Runtime(store, hw)
    # Future community submissions may add a different Docker match.
    runtime.references = [r for r in runtime.references if r["date"] == "2026-12-18"]
    runtime.references.append(
        {
            **runtime.references[0],
            "gpu": "Apple M3 Max",
            "profile": "apple-silicon",
            "runtime": "native",
            "provider": "local",
            "peak_mib": None,
        }
    )
    with LauncherServer(runtime) as server, playwright.sync_playwright() as pw:
        server.browser = True
        server.startup()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pw.chromium.launch() as browser:
                page = browser.new_page()
                page.set_default_timeout(5000)
                page.goto(server.url)
                el = page.locator
                expect(el("#timing")).to_contain_text("Vast.ai")
                expect(el(".switch small")).to_have_text(
                    ["11.87 s", "23.80 s", "35.90 s"]
                )
                el("[data-mode=detail]").click()
                expect(el("#rate")).to_have_text("15 fps")
                el("#database").click()
                expect(el("#tables th.selected")).to_have_text("Detail")
                expect(el('#tables th[aria-sort="ascending"]')).to_have_count(1)
                expect(el('#tables th[aria-sort="ascending"]')).to_have_text("Detail")
                expect(el("#tables")).to_contain_text("RunPod")
                expect(el("#tables")).to_contain_text("L40S")
                expect(el("#tables")).to_contain_text("RTX PRO 6000")
                check_preset_controls(page)
                page.keyboard.press("Escape")
                expect(el("#runtime")).to_have_value("native")
                expect(el("[data-mode=detail]")).to_have_attribute("aria-pressed", "true")
                el("[data-mode=balanced]").click()
                el("#database").click()
                expect(el("#tables select")).to_have_value("")
                expect(el('#tables th[aria-sort="ascending"]')).to_have_count(1)
                expect(el('#tables th[aria-sort="ascending"]')).to_have_text("Balanced")
                page.keyboard.press("Escape")
                el("#runtime").select_option("docker")
                expect(el("#timing")).to_contain_text("Profile example")
                expect(el("[data-mode=balanced] small")).to_have_text("48.37 s")
                el("#startup_updates").select_option("check")
                el("#save").click()
                expect(el("#message")).to_contain_text("Saved")
                assert store.load()["startup_updates"] == "check"
                expect(page.get_by_text("Report an issue")).to_have_attribute(
                    "href", f"https://github.com/{updates.REPO}/issues/new/choose"
                )
                el("#updates").click()
                expect(el("#releaseText")).to_contain_text("2027.1.0.0")
                el("#update").click()
                page.keyboard.press("Escape")
                assert not installed
                el("#update").click()
                el("#yes").click()
                expect(el("#status")).to_have_text("Update installed")
                expect(el("#launch")).to_be_disabled()
                assert installed == [(tmp_path, "2027.1.0.0")]
        finally:
            server.shutdown()
            thread.join()
