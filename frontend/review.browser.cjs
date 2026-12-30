const { chromium } = require("playwright"),
  fs = require("fs"),
  path = require("path"),
  assert = require("assert/strict");
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  const page = await browser.newPage({
    serviceWorkers: "block",
    viewport: { width: 1440, height: 950 },
  });
  const root = path.resolve(process.env.PARALLAX_ROOT || ".."),
    d = root + "/.parallax-dev/hindsight/three-event-pilot/2026azfg_qm32";
  const read = (p) => JSON.parse(fs.readFileSync(p)),
    meta = read(d + "/meta.json"),
    roster = read(d + "-roster.json");
  const video = fs.readFileSync(root + "/data/videos/2026azfg_qm32.mp4");
  const m = {
    key: "2026azfg_qm32",
    label: "Qualification 32",
    red_teams: roster.red,
    blue_teams: roster.blue,
    video_key: "abcdefghi12",
    red_score: null,
    blue_score: null,
  };
  const source_fps = read(d + "/bundle/manifest.json").fps;
  const reports = [
    {
      match: m.key,
      replay: "saved",
      broadcast: true,
      source_fps,
      ratings: [],
      phases: meta.summary.periods.map((x) => ({
        phase: x.label,
        start_s: x.start_frame / source_fps,
        end_s: x.end_frame / source_fps,
      })),
      points: [],
      actions: [],
      notes: [],
    },
  ];
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/*", async (r) => {
    const url = new URL(r.request().url()),
      p = url.pathname;
    if (url.origin !== "http://127.0.0.1:19299") return r.abort();
    if (p === "/" || p.startsWith("/assets/"))
      return r.fulfill({
        path: path.resolve("dist/client" + (p === "/" ? "/_shell.html" : p)),
      });
    if (p.includes("/broadcast/") || p === "/annotated") {
      const start = Number(
          (r.request().headers().range || "").match(/bytes=(\d+)/)?.[1] || 0,
        ),
        end = Math.min(video.length, start + 4 * 1024 * 1024);
      return r.fulfill({
        status: 206,
        body: video.subarray(start, end),
        headers: {
          "content-range":
            "bytes " + start + "-" + (end - 1) + "/" + video.length,
          "accept-ranges": "bytes",
          "content-type": "video/mp4",
        },
      });
    }
    return r.fulfill({
      json: p.endsWith("/current")
        ? {
            event_key: "2026azfg",
            event_name: "Flagstaff",
            matches: [m],
            teams: {},
          }
        : p === "/api/replays"
          ? [
              {
                match_key: m.key,
                status: "complete",
                id: "saved",
                video_url: "/annotated",
              },
            ]
          : p === "/api/replays/saved"
            ? meta
            : p.includes("/metric/")
              ? { teams: {} }
              : p.includes("/ratings/")
                ? reports
                : p.endsWith("/active")
                  ? { job_id: null }
                  : [],
    });
  });
  page.setDefaultTimeout(4200);
  await page.goto("http://127.0.0.1:19299/?match=2026azfg_qm32&team=6479");
  await page.waitForFunction(
    () => document.querySelector("video")?.readyState >= 2,
  );
  const panel = page.locator(".position-review");
  const capture = async (file) => {
    if (process.env.SHOTS)
      await page.screenshot({ path: process.env.SHOTS + "/" + file + ".png" });
  };
  const value = () => panel.locator(".position-counts b").allTextContents();
  await panel.waitFor();
  assert.deepEqual(await value(), ["0", "5", "21", "1,636"]);
  const player = page.locator("video").first();
  await player.evaluate((v) => {
    if (v.readyState < 2) throw Error("Chromium must support H.264 playback");
  });
  await capture("review");
  async function inspect(label, frame, state) {
    await panel.getByRole("button", { name: label }).click();
    await panel
      .locator(".position-head")
      .getByText(new RegExp(state))
      .waitFor();
    const [paused, time] = await player.evaluate((v) => [
      v.paused,
      v.currentTime,
    ]);
    assert.ok(paused && Math.abs(time - frame / source_fps) < 0.02);
  }
  await inspect(/Longest tentative ID/, 4062, "Tentative ID");
  await inspect(/Longest gap/, 4200, "Unknown");
  await page.setViewportSize({ width: 390, height: 844 });
  await panel.scrollIntoViewIfNeeded();
  await page.waitForTimeout(450);
  assert.equal(await page.evaluate(() => document.body.scrollWidth), 390);
  await capture("phone");
  await panel.getByRole("button", { name: "6413" }).click();
  await panel.getByText(/Longest measured run/).waitFor();
  assert.deepEqual(await value(), ["1,011", "301", "150", "200"]);
  await inspect(/Longest measured run/, 271, "Measured");
  await page.setViewportSize({ width: 1440, height: 950 });
  await page.waitForTimeout(450);
  await capture("measured");
  // Supplemental synthetic action verifies cue timing and the no-attribution display.
  reports[0].actions = [
    { robot: "6413", action: "shooting", t_start: 35, t_end: 37 },
  ];
  reports[0].points = [{ phase: "teleop", t: 36, splits: { 6413: 4 } }];
  await page.reload();
  await panel.getByRole("button", { name: /Next shooting clip/ }).waitFor();
  await page.getByRole("tab", { name: "Final", exact: true }).first().click();
  const cells = (team) =>
    page
      .locator(".stats tbody tr")
      .filter({ hasText: team })
      .locator("td")
      .allTextContents();
  assert.deepEqual((await cells("6479")).slice(1), ["—", "—", "—"]);
  assert.deepEqual((await cells("6413")).slice(1), ["1", "—", "4.0"]);
  await panel.getByRole("button", { name: /Next shooting clip/ }).click();
  await page.waitForFunction(() => {
    const v = document.querySelector("video");
    return v && !v.paused && v.currentTime >= 33 && v.currentTime < 35;
  });
  for (const frame of meta.frames) delete frame.robots;
  await page.reload();
  await page.locator(".stats tbody tr").first().waitFor();
  assert.equal(await panel.count(), 0);
  assert.deepEqual(errors, []);
  console.log(
    "Verified real Flagstaff capture, team changes and three frame seeks.",
  );
  await browser.close();
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
