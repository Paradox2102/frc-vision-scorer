// Built Studio with an isolated event. All requests are intercepted.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  const page = await browser.newPage({ serviceWorkers: "block" });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const event = {
    event_key: "2026demo",
    event_name: "Demo",
    n_matches: 4,
    year: 2026,
    metrics: [
      { key: "shooting_passing" },
      { key: "announcer" },
      { key: "defense_types" },
    ],
  };
  const row = (points) => ({
    n_counted: points.length,
    total_points_per_match: points.reduce((a, b) => a + b, 0) / points.length,
    auto_points_per_match: 0,
    matches: points.map((p, i) => ({
      match_key: "2026demo_qm" + (i + 1),
      total_points: p,
      auto_points: 0,
      teleop_points: p,
    })),
  });
  const teams = { 100: row([0, 4, 8, 12]), 200: row([7]), 300: row([3, 5, 7]) };
  const eventInfo = {
    ...event,
    teams: {},
    matches: Array.from({ length: 6 }, (_, i) => ({
      key: "2026demo_qm" + (i + 1),
      label: "Quals " + (i + 1),
      red_teams: [],
      blue_teams: [],
    })),
  };
  await page.route("**/*", (r) => {
    const url = new URL(r.request().url());
    const p = url.pathname;
    if (p.startsWith("/assets/") || p === "/scouting")
      return r.fulfill({
        path: path.resolve(
          "dist/client" + (p === "/scouting" ? "/_shell.html" : p),
        ),
      });
    if (!p.startsWith("/api/")) return r.abort();
    if (p === "/api/scouting/events") return r.fulfill({ json: [event] });
    if (p.startsWith("/api/event/")) return r.fulfill({ json: eventInfo });
    if (p.endsWith("/teams"))
      return r.fulfill({
        json: {
          teams: Object.entries(teams).map(([team, row]) => ({
            team_number: +team,
            n_matches: row.n_counted,
          })),
        },
      });
    if (p.endsWith("/metric/shooting_passing"))
      return r.fulfill({
        json: {
          teams,
          sources: teams[100].matches.map((match, i) => ({
            ...match,
            clock_periods: i === 2 ? ["auto"] : ["auto", "teleop"],
          })),
          skipped: [
            {
              match_key: "2026demo_qm5",
              reason: "no match clock (summary.periods)",
            },
          ],
        },
      });
    if (p.endsWith("/metric/announcer"))
      return r.fulfill({
        json: { teams: { 100: { n_mentions: 1, issues: 0 } } },
      });
    if (p.endsWith("/metric/defense_types"))
      return r.fulfill({
        json: {
          params: { defending_match_s: 10 },
          teams: {
            100: {
              matches: teams[100].matches.map((m, i) => ({
                ...m,
                def_s: i * 5,
                defended_s: 12,
                counted: i !== 1,
              })),
            },
          },
        },
      });
    if (p.includes("/paths/")) return r.fulfill({ json: { tracks: [] } });
    if (p.includes("/field-image/")) return r.fulfill({ json: {} });
    return r.fulfill({ json: [] });
  });
  await page.goto("http://localhost:19299/scouting?team=100");
  const rows = page.locator(".spread-team");
  await rows.first().waitFor();
  const coverage = page.locator(".match-coverage");
  await coverage
    .getByText("4 of 6 scheduled matches have scouting data")
    .click();
  assert.match(await coverage.innerText(), /No completed replay · Quals 6/);
  assert.match(
    await coverage.innerText(),
    /Quals 5 · Replay skipped \(no match clock\)/,
  );
  assert.match(
    await coverage.innerText(),
    /Quals 3 · Only the autonomous clock was detected/,
  );
  await coverage.locator("summary").click();
  assert.match(await rows.first().innerText(), /^200/);
  assert.equal(await rows.locator(".key-band").count(), 2);
  assert.equal(await rows.locator(".key-dot").count(), 8);
  assert.equal(await rows.locator(".plot-median").count(), 2);
  assert.equal(await rows.locator(".whisker").count(), 2);
  assert.equal(await rows.first().locator(".key-band").count(), 0);
  await page.getByText("How to read the box plot").waitFor();
  assert.deepEqual(await page.locator(".plot-readout dd").allTextContents(), [
    "0",
    "3",
    "6",
    "9",
    "12",
    "6",
  ]);
  assert.equal(
    await page.locator(".bar-grid a").first().getAttribute("href"),
    "/?match=2026demo_qm1&team=100",
  );
  await page.getByRole("combobox", { name: "Order teams by" }).click();
  await page.getByRole("option", { name: "Highest match" }).click();
  assert.match(await rows.first().innerText(), /^100/);
  await page.getByText("Compare teams", { exact: true }).click();
  await page.getByRole("combobox", { name: "Compare team 100 with" }).click();
  await page.getByRole("option", { name: "200", exact: true }).click();
  await page.keyboard.press("Escape");
  await page.locator(".versus-line").nth(1).waitFor();
  assert.equal(await page.locator(".versus-line").count(), 10);
  await page.reload();
  await page.locator(".versus-line").nth(1).click();
  await page.getByText("Compare team 200 with", { exact: true }).waitFor();
  assert.equal(await page.locator(".versus-line").count(), 10);
  await page.setViewportSize({ width: 390, height: 810 });
  await page.getByText("Box plot", { exact: true }).click();
  await page.locator(".bars-scroll[data-compact=true]").waitFor();
  assert.ok(
    await page.evaluate(
      () =>
        document.body.scrollWidth === 390 &&
        document.querySelector("main").scrollWidth <= 390,
    ),
  );
  await page.getByRole("combobox", { name: "Compare metric" }).click();
  await page.getByRole("option", { name: "Commentary" }).click();
  await page.getByRole("columnheader", { name: "Mentions" }).waitFor();
  assert.equal(await page.locator(".spread-team").count(), 0);
  await page.goto("http://localhost:19299/scouting?event=2026demo&team=100");
  await page.getByText("Scouting report", { exact: true }).waitFor();
  const profile = page.locator(".team-report");
  await profile.getByText("6 hub points", { exact: true }).waitFor();
  assert.match(
    await profile.locator(".bench-row").first().innerText(),
    /1 \/ 2/,
  );
  assert.equal(
    await profile.locator(".match-tiles a[data-level=high]").count(),
    5,
  );
  assert.equal(
    await profile.locator(".match-tiles a[data-level=missing]").count(),
    2,
  );
  await profile
    .locator(".bench-row")
    .filter({ hasText: "Defense · s" })
    .click();
  await profile.getByText("Match by match · Defense · s").waitFor();
  assert.equal(await profile.locator("#team-stats tbody tr").count(), 4);
  assert.equal(
    await profile.locator(".match-tiles a").first().getAttribute("href"),
    "/?match=2026demo_qm1&team=100",
  );
  await page.reload();
  await profile.getByText("Match by match · Defense · s").waitFor();
  assert.ok(
    await page.evaluate(
      () => document.querySelector("main").scrollWidth <= 390,
    ),
  );
  await page
    .getByRole("button", { name: "Event comparison", exact: true })
    .click();
  await rows.first().waitFor();
  assert.equal(
    await page.getByRole("combobox", { name: "Compare metric" }).inputValue(),
    "Defense",
  );
  await page.locator("#teamList .list button").nth(1).click();
  await profile.getByText("7 hub points", { exact: true }).waitFor();
  assert.match(await profile.locator(".bench-row").first().innerText(), /—/);
  assert.deepEqual(errors, []);
  console.log(
    "Passed isolated scouting charts, comparison links and mobile checks",
  );
  await browser.close();
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
