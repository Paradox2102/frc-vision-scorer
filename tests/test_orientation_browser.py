"""Check the standard-mode job and replay controls without starting a scorer."""

from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api")
STATIC = Path(__file__).resolve().parents[1] / "web" / "static"


def test_orientation_is_per_job_and_per_replay():
    def respond(route):
        if route.request.url == "http://127.0.0.1/":
            return route.fulfill(path=STATIC / "index.html")
        return route.abort()

    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch()
        page = browser.new_page()
        page.route("**/*", respond)
        page.goto("http://127.0.0.1/")
        page.add_style_tag(path=STATIC / "style.css")
        page.add_script_tag(path=STATIC / "app.js")
        page.evaluate("""() => {
            scorer = Object.create(VisionScorer.prototype);
            scorer.replayVideo = document.getElementById('replayVideo');
            scorer.setStatus = scorer.showOcrSetup = scorer.refreshDiagnosticButtonVisibility = () => {};
            document.getElementById('matchSetupSection').style.display = 'block';
            document.getElementById('uploadArea').style.display = 'block';
            document.getElementById('youtubeUrl').value = 'fixture';
            window.submissions = [];
            window.fetch = async (url, opts) => {
                if (url === '/api/tracker_models') return {json: async () => ({
                    backends: [{id:'sam3'}, {id:'detector'}], models: [], robot_orientation: true,
                    default_backend: 'detector', whole_match: true, detector_batch_size: 1
                })};
                submissions.push(JSON.parse(opts.body.get('config_json') || '{}'));
                return {json: async () => ({job_id: 'r1'})};
            };
        }""")
        option = page.locator("#robotOrientation")
        assert option.is_visible() and not option.is_checked()

        def submit():
            page.evaluate("scorer.handleSubmit({preventDefault(){}})")
            return page.evaluate("submissions.at(-1)")

        assert "robot_orientation" not in submit()
        paths = page.locator("#wholeMatch")
        assert "whole_match" not in submit()
        paths.evaluate("el => el.checked = true")
        assert submit()["whole_match"] is True
        assert not paths.is_checked()
        option.check()
        assert submit()["robot_orientation"] is True
        assert not option.is_checked()
        page.evaluate("scorer.populateTrackerModels()")
        assert option.is_checked() and paths.is_checked()
        assert page.locator("#trackingBackend").input_value() == "detector"
        batch = page.get_by_label("Robot detector batch size")
        assert batch.is_visible()
        assert batch.locator("option:checked").inner_text() == "Server default (1)"
        assert "detector_batch_size" not in submit()
        batch.select_option("8")
        assert submit()["detector_batch_size"] == 8
        assert batch.input_value() == ""
        page.evaluate("scorer.syncDetectorBatchDefault(4)")
        assert batch.locator("option:checked").inner_text() == "Server default (4)"
        batch.select_option("1")
        assert submit()["detector_batch_size"] == 1
        batch.select_option("8")
        page.locator("#trackingBackend").select_option("sam3", force=True)
        assert batch.is_hidden()
        assert "detector_batch_size" not in submit()
        page.locator("#trackingBackend").select_option("detector", force=True)
        assert batch.is_visible() and batch.input_value() == ""
        paths.evaluate("el => el.checked = false")
        assert submit()["whole_match"] is False
        assert paths.is_checked() and submit()["whole_match"] is True
        assert page.locator("#trackingBackend").input_value() == "detector"
        page.locator("#trackingBackend").evaluate(
            """el => { el.value = 'detector'; el.dispatchEvent(new Event('change')); }"""
        )
        for group in ("sam3ChunkGroup", "sam2ModelGroup", "sam2VramGroup"):
            assert (
                page.locator("#" + group).evaluate("el => el.style.display") == "none"
            )
        option.uncheck()
        assert submit()["robot_orientation"] is False
        page.evaluate("""() => {
            document.getElementById('replaysView').style.display = 'block';
            document.getElementById('replayPlayer').style.display = 'block';
            window.showReplay = (status, stale) => scorer.applyReplayRenderState('r1', {
                render_status: 'rendered', render_stale: stale,
                render_stats:{orientation: status && {status, directed: 0, reason: 'Unavailable'}}
            });
        }""")
        control = page.locator("#replayOrientation")
        link = page.locator("#replayDownloadVideo")
        page.evaluate("""() => {
            scorer._replayOpenId = 'r1';
            scorer.scheduleReplayRenderPoll = () => {};
            window.fetch = async (url, opts) => {
                window.renderRequest = [url, opts.method];
                return {ok:true, json:async () => ({status:'queued'})};
            };
        }""")
        page.evaluate("showReplay('available')")
        button = page.locator("#replaySam3Btn")
        assert button.is_visible() and button.is_enabled()
        page.evaluate("scorer.requestReplayRender(true)")
        assert page.evaluate("renderRequest") == ["/api/replays/r1/render?sam3_overlay=true", "POST"]
        assert button.is_disabled()
        page.evaluate("showReplay('available')")
        page.evaluate("scorer.requestReplayRender()")
        assert page.evaluate("renderRequest") == ["/api/replays/r1/render", "POST"]
        page.evaluate("showReplay(null)")
        assert control.is_hidden()
        page.evaluate("showReplay('available')")
        assert control.is_visible() and control.is_checked()
        assert "orientation=true" in link.get_attribute("href")
        assert "orientation=true" in page.locator("#replayVideo").get_attribute("src")
        control.uncheck()
        assert "orientation=true" not in link.get_attribute("href")
        assert "orientation=true" not in page.locator("#replayVideo").get_attribute(
            "src"
        )
        page.evaluate("showReplay('unavailable')")
        assert (
            control.is_disabled() and page.locator("#replayOrientationData").is_hidden()
        )
        page.evaluate("showReplay('available', true)")
        assert control.is_hidden() and not link.get_attribute("href")
        page.evaluate("""() => {
            document.body.dataset.mode = 'debug';
            scorer.showReplayPaths('r1', {
                status: 'complete', visible: 80, estimated: 4, prepare_s: 1, solve_s: 0.5
            });
        }""")
        download = page.locator("#replayDownloadPaths")
        assert download.is_visible()
        assert (
            download.get_attribute("href")
            == "/api/replays/r1/download/data?whole_match=true"
        )
        assert "4 estimated" in page.locator("#replayPathStatus").inner_text()
        page.evaluate(
            "scorer.showReplayPaths('r2', {status:'failed', error:'missing weights'})"
        )
        assert download.is_hidden() and download.get_attribute("href") is None
        assert "missing weights" in page.locator("#replayPathStatus").inner_text()
        page.evaluate("scorer.showReplayPaths('r3', null)")
        assert page.locator("#replayPathBar").is_hidden()
        browser.close()
