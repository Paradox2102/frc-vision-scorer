// Exercise the built SPA with intercepted requests. No live scorer or provider.
const assert = require("node:assert/strict");
const { chromium } = require("playwright"),
  path = require("path");
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  const errors = [],
    posts = [];
  let multiple = false;
  let renderStatus = null;
  let missing = false,
    failure = "";
  const page = await browser.newPage({
    serviceWorkers: "block",
    colorScheme: "light",
    viewport: { width: 1250, height: 830 },
  });
  page.setDefaultTimeout(4000);
  const offer = {
    provider: "Jarvis Labs",
    gpu: "RTX-PRO6000",
    vram: 96,
    region: "IN2",
    rate: 2.19,
    currency: "USD",
    spot: false,
  };
  let inventory = [offer];
  const now = Date.now() / 1000;
  const matches = [8, 9, 10, 11].map((n) => ({
    key: "2026cur_qm" + n,
    label: "Qualification " + n,
    blue_teams: ["2102", "254", "118"],
    red_teams: ["1678", "971", "2056"],
    blue_score: 148,
    red_score: 121,
    video_key: "abcdefghi12",
  }));
  const jobs = [
    "Waiting",
    "Tracking robots and analyzing commentary",
    "Complete",
    "Failed",
  ].map((stage, i) => ({
    id: "id" + i,
    offer,
    match: matches[i].key,
    stage,
    created: now - 1000,
    started: i ? now - 900 : null,
    rental_start: i ? now - 870 : null,
    released: i > 1 ? now - 30 : null,
    finished: i > 1 ? now - 20 : null,
    processing_start: i === 1 ? now - 860 : undefined,
    progress: i === 1 ? 100 : undefined,
    phase: i === 1 ? "Waiting for final labels and replay" : undefined,
    polled_at: now,
    minutes: 90,
    slots: 1,
    config: {},
    failed_at: i === 3 ? "Checking availability and rate" : undefined,
  }));
  let watch = { enabled: false };
  const accountActions = [];
  const accounts = ["Jarvis Labs", "Lambda Cloud", "Vast.ai", "RunPod"].map(
    (provider, i) => ({
      provider,
      slug: ["jarvis", "lambda", "vast", "runpod"][i],
      variable: ["JL_API_KEY", "LAMBDA_API_KEY", "VASTAI_API", "RUNPOD_API"][i],
      source: "",
      saved: false,
    }),
  );
  page.on("pageerror", (e) => errors.push(e.message));
  await page.route("**/*", async (r) => {
    const url = new URL(r.request().url()),
      p = url.pathname;
    if (url.origin !== "http://127.0.0.1:19299") return r.abort();
    if (multiple) {
      if (p === "/api/replays")
        return r.fulfill({
          json: ["auto", "full"].map((id) => ({
            id,
            match_key: "2026cur_qm8",
            status: "complete",
            render_status: renderStatus,
            video_url: "/fixture",
          })),
        });
      if (p.endsWith("/metrics"))
        return r.fulfill({
          json: { sources: [{ match_key: "2026cur_qm8", replay_id: "full" }] },
        });
      if (p === "/api/replays/full") return r.fulfill({ json: { frames: [] } });
    }
    if (!p.startsWith("/api/")) {
      if (!["/analyze", "/admin", "/"].includes(p) && !p.startsWith("/assets/"))
        return r.abort();
      return r.fulfill({
        path: path.resolve(
          "dist/client" + (p.startsWith("/assets/") ? p : "/_shell.html"),
        ),
      });
    }
    if (p === "/api/cloud/accounts")
      return r.fulfill({ json: { accounts, preview: false } });
    if (p === "/api/cloud/accounts/runpod") {
      const { action, key } = r.request().postDataJSON();
      accountActions.push(action);
      if (action === "save") assert.equal(key, "browser-fixture");
      else assert.equal(key, undefined);
      if (action !== "check")
        Object.assign(accounts[3], {
          source: action === "save" ? "Saved in Studio" : "",
          saved: action === "save",
        });
      return r.fulfill({ json: { ok: true } });
    }
    if (failure && p.endsWith("/" + failure))
      return r.fulfill({
        status: 503,
        json: { detail: "Unavailable " + failure },
      });
    if (failure === "partial" && p.includes("/calibration"))
      return r.fulfill({
        json: {
          running: false,
          cameras: {
            main: { status: "confirmed" },
            corner_left: { status: "failed" },
          },
        },
      });
    if (p.endsWith("/model-preflight"))
      return r.fulfill({
        json: {
          blocked: failure === "models" ? ["weights", "checkpoint"] : [],
          offline: false,
          checkpoint_bytes: 3450062241,
          local_timeout: 2400,
          cache_ready: true,
          weights_bytes: 359000000,
        },
      });
    if (p.endsWith("/timeouts"))
      return r.fulfill({
        json:
          failure === "guard"
            ? { guard: "unconfigured", jobs: [], watch: [] }
            : { guard: "native", jobs: [45, 60], watch: [60] },
      });
    if (missing && p.endsWith("/current"))
      return r.fulfill({ status: 404, json: {} });
    if (r.request().method() === "POST") {
      const body = r.request().postDataJSON();
      posts.push({ p, body });
      if (p.endsWith("/watch"))
        watch = {
          ...body,
          id: "watch1",
          enabled: true,
          pending: ["2026cur_qm8"],
          expires: now + 3600,
          submitted: 0,
          completed: 0,
          reported: 0,
          limit: 1,
          message: "Checking for videos",
        };
      if (p.endsWith("/watch/stop")) watch = { ...watch, enabled: false };
      return r.fulfill({ json: p.includes("/watch") ? watch : { ok: true } });
    }
    return r.fulfill({
      json: p.endsWith("/current")
        ? {
            event_key: "2026cur",
            event_name: "Curie Division",
            matches,
            teams: {},
          }
        : p.includes("/calibration")
          ? { running: false, cameras: { main: { status: "confirmed" } } }
          : p.endsWith("/watch")
            ? watch
            : p.endsWith("/preview")
              ? {
                  ready: 48,
                  processed: 45,
                  eligible: matches.slice(0, 3).map((m) => m.key),
                }
              : p.endsWith("/jobs")
                ? jobs
                : p.endsWith("/offers")
                  ? inventory
                  : p.endsWith("/active")
                    ? { job_id: null }
                    : [],
    });
  });
  for (const [name, url] of [
    ["admin", "/admin"],
    ["queue", "/analyze#cloud"],
    ["single", "/analyze?match=2026cur_qm10"],
  ]) {
    await page.goto("http://127.0.0.1:19299" + url);
    await page.waitForTimeout(500);
    const scheme = page.getByRole("button", { name: "Dark mode" });
    if (name === "queue") {
      // Full page navigation from Admin must keep the mobile selection.
      assert.equal(await scheme.getAttribute("aria-pressed"), "true");
      await scheme.click();
    }
    if (name === "single")
      await page
        .getByText("Process video", { exact: true })
        .first()
        .click({ timeout: 3000 });
    for (const width of [1250, 390]) {
      await page.setViewportSize({ width, height: 840 });
      await page.waitForTimeout(420);
      assert.equal(await page.evaluate(() => document.body.scrollWidth), width);
      if (name === "queue")
        assert.ok(
          await page
            .getByText("Waiting for final labels and replay")
            .isVisible(),
        );
      if (process.env.SHOTS)
        await page.screenshot({
          path: process.env.SHOTS + "/" + name + width + ".png",
          fullPage: name !== "single",
        });
      if (name !== "single") {
        await scheme.click();
        assert.equal(await scheme.getAttribute("aria-pressed"), "true");
        if (process.env.SHOTS)
          await page.screenshot({
            path: process.env.SHOTS + "/" + name + width + "-dark.png",
            fullPage: true,
          });
        if (name !== "admin" || width !== 390) await scheme.click();
      }
    }
    await page.setViewportSize({ width: 1250, height: 840 });
  }
  const button = (name) => page.getByRole("button", { name });
  const go = async (path) => {
    await page.goto("http://127.0.0.1:19299" + path);
  };
  const shot = async (name) => {
    if (process.env.SHOTS) {
      await page.waitForTimeout(350);
      await page.screenshot({
        path: process.env.SHOTS + "/" + name + ".png",
        fullPage: true,
      });
    }
  };
  assert.equal(posts.length, 0);
  await button("GPU accounts").click();
  await button(/RunPod/).click();
  const field = page.getByLabel("API key", { exact: true });
  assert.equal(await field.getAttribute("type"), "password");
  await field.fill("browser-fixture");
  await button(/Vast.ai/).click();
  assert.equal(await field.inputValue(), "");
  await button(/RunPod/).click();
  await field.fill("browser-fixture");
  await button("Save key").click();
  await page.getByText(/Key saved/).waitFor();
  assert.equal(await field.inputValue(), "");
  await button("Check access").click();
  await page.getByText(/Read access confirmed/).waitFor();
  assert.equal(
    await page.evaluate(() =>
      JSON.stringify([localStorage, sessionStorage]).includes(
        "browser-fixture",
      ),
    ),
    false,
  );
  await button("Remove key").click();
  await button("Confirm removal").click();
  await page.getByText(/Saved key removed/).waitFor();
  assert.deepEqual(accountActions, ["save", "check", "remove"]);
  assert.equal(posts.length, 0);
  await page.keyboard.press("Escape");
  await field.waitFor({ state: "hidden" });
  await page.getByRole("combobox", { name: "Limit per match" }).click();
  assert.equal(await page.getByRole("option").count(), 2);
  await page.keyboard.press("Escape");
  await button(/Queue 1 match/).evaluate((el) => {
    el.click();
    el.click();
  });
  await page.waitForURL("**/analyze?match=2026cur_qm10#cloud");
  assert.equal(posts[0].p, "/api/cloud/jobs");
  assert.deepEqual(posts[0].body, {
    match: matches[2].key,
    offer,
    minutes: 60,
    alongside: ["id0", "id1"],
    more: [],
    slots: 1,
    auto: false,
    analysis_mode: "standard",
    overlay: false,
  });
  await go("/analyze?match=2026cur_qm8");
  await button("Process video").first().click();
  await page.getByText(/is already in the queue/).waitFor();
  assert.ok(await button(/Queue 1 match/).isDisabled());
  accounts[2].saved = accounts[3].saved = true;
  await go("/admin");
  const providerInput = page.getByRole("combobox", {
    name: "Provider",
    exact: true,
  });
  await page.waitForFunction(
    () => document.querySelector('input[value="Vast.ai"]') !== null,
  );
  assert.equal(await providerInput.inputValue(), "Vast.ai");
  await providerInput.click();
  await page.getByRole("option", { name: "Jarvis Labs" }).click();
  accounts[2].saved = accounts[3].saved = false;
  await button("GPU accounts").click();
  await button(/Vast.ai/).click();
  await page.getByText(/VASTAI_API/).waitFor();
  await page.keyboard.press("Escape");
  await field.waitFor({ state: "hidden" });
  await page.getByRole("combobox", { name: "Provider" }).click();
  for (const a of accounts)
    await page.getByRole("option", { name: a.provider }).waitFor();
  await page.keyboard.press("Escape");
  await button(/Existing \+ new/).click();
  await page.getByPlaceholder("Choose an available GPU").click();
  await page.getByRole("option").first().click();
  await page.getByText(/could use all/).waitFor();
  await page.getByRole("combobox", { name: "Match timeout" }).click();
  assert.equal(await page.getByRole("option").count(), 1);
  await page.keyboard.press("Escape");
  await shot("backlog");
  await button("Review automation").click();
  await page.getByText(/Authorize automatic/).waitFor();
  assert.equal(posts.length, 1);
  await button(/Enable watch/).click();
  await button("Stop watching").waitFor();
  assert.deepEqual(posts[1].body, {
    expected_watch_id: null,
    event: "2026cur",
    minutes: 60,
    hours: 24,
    budget_cents: 300,
    offer,
    backlog: true,
    slots: 1,
    authorize: true,
  });
  await shot("watch");
  await button("Stop watching").click();
  await button(/New videos only/).waitFor();
  assert.deepEqual(posts[2], {
    p: "/api/cloud/watch/stop",
    body: { id: "watch1" },
  });
  await page.getByPlaceholder("Choose an available GPU").click();
  await page.getByRole("option").first().click();
  await button("Review automation").click();
  await button(/Enable watch/).click();
  await button("Stop watching").waitFor();
  assert.equal(posts[3].body.backlog, false);
  await button("Stop watching").click();
  await button(/New videos only/).waitFor();
  missing = true;
  jobs[1].stage = "Cleanup required";
  jobs[2].failed_at = "Cleanup required";
  await page.setViewportSize({ width: 390, height: 840 });
  await go("/analyze#cloud");
  await button("Retry cleanup").waitFor();
  await page.getByText("Cleanup recovered", { exact: true }).waitFor();
  assert.equal(
    await page.getByText("Cleanup required", { exact: true }).count(),
    1,
  );
  assert.equal(
    await page.getByText("Waiting for final labels and replay").count(),
    0,
  );
  await shot("cleanup");
  await button("Retry cleanup").click();
  await page.getByText(/Request sent/).waitFor();
  assert.equal(posts[5].p, "/api/cloud/jobs/id1/stop");
  assert.equal(posts.length, 6);
  missing = false;
  jobs[1] = {
    ...jobs[1],
    stage: "Sending local SAM 3 checkpoint",
    processing_start: undefined,
    upload_start: now - 450,
    deadline: now + 270,
    model_source: "Local",
    sam3_total: 3450062241,
    sam3_bytes: 1725031121,
    sam3_mbps: 15.75,
  };
  jobs[3].failed_at = "Sending local SAM 3 checkpoint";
  await page.reload();
  await page.getByText(/Processing pending/).waitFor();
  await page.getByText(/Check Hub access and upload speed/).waitFor();
  assert.equal(await page.getByText(/100%/).count(), 0);
  assert.equal(
    await page.getByRole("progressbar", { name: "Tracking progress" }).count(),
    0,
  );
  await page.getByText(/15.8 Mbps/).waitFor();
  await page.getByRole("progressbar", { name: "SAM 3 upload" }).waitFor();
  await shot("upload");
  const failed = jobs[3];
  jobs[3] = {
    ...failed,
    failed_at: "Processing match",
    timed_out: true,
    minutes: 45,
  };
  await page.reload();
  await page.getByText(/45 min limit reached/).waitFor();
  jobs[3] = {
    ...failed,
    failed_at: "Processing match",
    scorer_error: "Check Git LFS before retrying.",
  };
  await page.reload();
  await page.getByText(/Check Git LFS before retrying/).waitFor();
  jobs[3] = {
    ...failed,
    failed_at: "Provisioning GPU",
    create_rejected: true,
    machine: undefined,
    rental_start: now - 60,
    released: now - 52,
  };
  await page.reload();
  const rejected = page.getByText(/Provider declined the request/);
  await rejected.waitFor();
  const row = page.locator("tr").filter({ has: rejected });
  assert.equal(await row.locator('[data-field="Cost"]').innerText(), "—");
  assert.equal(await row.getByText(/Release confirmed/).count(), 0);
  jobs[3] = failed;
  jobs[1] = {
    ...jobs[1],
    stage: "Processing on one GPU · wave 1",
    processing_start: now - 370,
    progress: 55,
    workers: 3,
    tasks: [
      {
        id: "a",
        match: "2026cur_qm5",
        started: now - 250,
        wave: 1,
        phase: "Reader startup reported · awaiting analysis",
        progress: 55,
        polled_at: now,
      },
      {
        id: "b",
        match: "2026cur_qm6",
        started: now - 250,
        wave: 1,
        phase: "Tracking pipeline",
        progress: 97,
        polled_at: now - 115,
      },
      {
        id: "c",
        match: "2026cur_qm7",
        started: now - 250,
        wave: 1,
        phase: "Transferring replay",
      },
    ],
  };
  await page.reload();
  await page.getByText(/Reader startup reported/).waitFor();
  await page.getByText(/Update delayed.*97%/).waitFor();
  await page.getByText("Transferring replay").waitFor();
  assert.equal(await page.getByText(/55%/).count(), 0);
  assert.equal(await page.evaluate(() => document.body.scrollWidth), 390);
  await shot("phases");
  failure = "jobs";
  await page.reload();
  await button("Retry queue").waitFor();
  await page.getByText("Queue unknown", { exact: true }).waitFor();
  assert.equal(await page.getByText(/No runs launched/).count(), 0);
  failure = "watch";
  await go("/admin");
  await page.getByText("Status unknown", { exact: true }).waitFor();
  assert.equal(await page.getByText("Automation off").count(), 0);
  failure = "preview";
  await button("Retry status").click();
  await button("Review automation").waitFor();
  await go("/admin");
  await page.getByText("Unavailable preview").waitFor();
  failure = "";
  await button("Check feed").click();
  await page.getByText("Available outside queue").waitFor();
  failure = "offers";
  await go("/admin");
  await page.getByText("Unavailable offers").waitFor();
  assert.equal(await button("Review automation").count(), 0);
  failure = "models";
  await go("/admin");
  await page.getByText("Model setup required").waitFor();
  assert.equal(await button("Review automation").count(), 0);
  await shot("blocked");
  failure = "guard";
  await go("/admin");
  await page.getByText(/Configure Jarvis AutoPause/).waitFor();
  assert.equal(await button("Review automation").count(), 0);
  // Simulate a cheaper fallback and separate spot / memory tiers on mobile.
  failure = "";
  inventory = [
    { ...offer, area: "US West", region: "US-CA-1", rate: 0.499654321 },
    { ...offer, area: "US East", region: "US-VA-1", rate: 0.3 },
    { ...offer, area: "US East", region: "US-VA-2", rate: 0.6 },
    { ...offer, area: "US East", spot: true, rate: 0.1 },
    { ...offer, area: "US East", vram: 48, rate: 0.25 },
  ];
  await go("/admin");
  const region = page.getByRole("combobox", { name: "Preferred region" });
  await region.click();
  await page.getByRole("option", { name: "US West", exact: true }).click();
  await page.getByPlaceholder("Choose an available GPU").click();
  assert.equal(await page.getByRole("option").count(), 3);
  await page.getByRole("option", { name: /\$0.30–\$0.60/ }).click();
  await page.getByText(/Best match · US-CA-1/).waitFor();
  const maxPrice = page.getByLabel("Max / hour (USD)");
  assert.equal(await maxPrice.inputValue(), "0.5");
  await maxPrice.fill("0.4");
  await page.getByText(/Fallback · US-VA-1/).waitFor();
  await maxPrice.fill("0.2");
  assert.ok(await button("Review automation").isDisabled());
  await maxPrice.fill("0.4");
  await button("Review automation").click();
  await page.getByText(/US West preferred at up to \$0.40/).waitFor();
  await button("Back to settings").click();
  await page.reload();
  await page.getByPlaceholder("Choose an available GPU").waitFor();
  assert.equal(await region.inputValue(), "US West");
  inventory = [offer];
  failure = "partial";
  await go("/admin");
  await page.getByPlaceholder("Choose an available GPU").click();
  await page.getByRole("option").first().click();
  await page.getByText(/Left corner .*failed/).waitFor();
  assert.ok(await button("Review automation").isDisabled());
  await shot("partial");
  failure = "";
  await go("/admin");
  await page.getByPlaceholder("Choose an available GPU").click();
  await page.getByRole("option").first().click();
  await button("Review automation").click();
  await button(/Enable watch/).waitFor();
  watch = {
    ...watch,
    id: "watch2",
    enabled: true,
    message: "Waiting for the selected GPU and rate",
  };
  await page
    .getByText(/event watch changed during review/)
    .waitFor({ timeout: 9000 });
  assert.ok(await button(/Enable watch/).isDisabled());
  await page.keyboard.press("Escape");
  await page.getByText(/Only the approved GPU/).waitFor();
  missing = true;
  await go("/admin");
  await button("Stop watching").waitFor();
  await shot("restarted");
  assert.equal(posts.length, 6);
  missing = false;
  multiple = true;
  await page.setViewportSize({ width: 1250, height: 840 });
  const full = page.waitForRequest("**/api/replays/full");
  await go("/?match=2026cur_qm8");
  await full;
  assert.match(
    await page.getByRole("combobox", { name: "Replay" }).inputValue(),
    /Scouting.*full/,
  );
  renderStatus = "rendering";
  await go("/?match=2026cur_qm8&replay=auto");
  await page.getByText(/Scouting grades and timing belong/).waitFor();
  await page.getByText(/Preparing the annotated video locally/).waitFor();
  assert.equal(await page.locator("video").count(), 0);
  renderStatus = "rendered";
  await page.locator("video").waitFor({ state: "attached", timeout: 12000 });
  assert.equal(await page.locator("video").getAttribute("src"), "/fixture");
  multiple = false;
  Object.assign(jobs[2], {
    config: { auto_period_only: false },
    cleanup_failed: true,
    rental_start: now - 8120,
    released: now - 50,
    deadline: now - 4520,
  });
  await go("/analyze?match=2026cur_qm10");
  await button("Process video").first().click();
  await page.getByText(/Example · 45 min each/).waitFor();
  assert.equal(await page.getByText(/Average rental/).count(), 0);
  assert.deepEqual(errors, []);
  console.log("Passed isolated cloud UI checks");
  await browser.close();
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
