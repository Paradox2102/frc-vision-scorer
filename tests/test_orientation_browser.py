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
                    backends: [], models: [], robot_orientation: true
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
        option.check()
        assert submit()["robot_orientation"] is True
        assert not option.is_checked()
        page.evaluate("scorer.populateTrackerModels()")
        assert option.is_checked()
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
        browser.close()
