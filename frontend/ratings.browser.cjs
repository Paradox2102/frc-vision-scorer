// Isolated smoke test. No scorer, network or real browser storage required.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    const page = await browser.newPage();
    const grade = {
      value: null,
      confidence: null,
      reason: "Too little tracking",
    };
    const ratings = process.env.RATINGS_JSON
      ? JSON.parse(fs.readFileSync(process.env.RATINGS_JSON))["6479"].ratings
      : ["auto", "teleop", "endgame"].map((key, i) => ({
          key,
          label: ["Autonomous", "Teleop", "Endgame"][i],
          start: [0, 20, 130][i],
          end: [20, 130, 160][i],
          performance: grade,
          stability: grade,
          drive: grade,
          defense: grade,
          evidence: {
            observed_s: 0,
            measured_s: 0,
            tentative_s: 0,
            coasting_s: 0,
            estimated_s: 0,
            unknown_s: [20, 110, 30][i],
          },
        }));
    const row = {
      match: "QM32",
      replay: "sample",
      ratings,
      phases: [],
      notes: [],
    };
    await page.route("**/*", (route) =>
      route.request().url().endsWith("/6479")
        ? route.fulfill({ json: [row] })
        : route.fulfill({
            contentType: "text/html",
            body: '<body style="font:16px Arial;background:#142032;color:white;--secondary:#243146;--foreground:white;--border:#45586e;--muted-foreground:#adbdcb"><div id="ratingsPanel"></div>',
          }),
    );
    await page.goto("http://localhost/");
    const dir = path.join(__dirname, "../web/static");
    await page.addStyleTag({ path: path.join(dir, "scouting_ratings.css") });
    await page.addScriptTag({ path: path.join(dir, "scouting_ratings.js") });
    const load = () => page.evaluate(() => MatchRatings.show("sample", 6479));
    const cell = page.locator('[data-id="teleop.stability"]');
    await load();
    assert.equal(await cell.textContent(), "—");
    assert.match(
      await page.locator(".rt-detail").innerText(),
      /0 of 110 s with usable speed/,
    );
    for (const width of [1280, 390]) {
      await page.setViewportSize({ width, height: 850 });
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
      if (process.env.SHOTS)
        await page.screenshot({
          path: path.join(process.env.SHOTS, "ratings" + width + ".png"),
          fullPage: true,
        });
    }
    await page.locator(".rt-edit button").nth(3).click();
    await load();
    assert.match(await cell.textContent(), /4.*✎/);
    await page.getByText("Reset", { exact: true }).click();
    assert.equal(await cell.textContent(), "—");
    console.log("Ratings responsive and scout edits preserved.");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
