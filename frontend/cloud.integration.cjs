// Called by tests/test_studio_cloud.py against its short-lived isolated app.
const { chromium } = require("playwright"),
  assert = require("node:assert/strict");
const [base, step] = process.argv.slice(2);
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
(async () => {
  assert.ok(process.env.TEST_SCORER_PROOF);
  const proof = await (
    await fetch(base + "/__isolated_test__", { redirect: "error" })
  ).json();
  assert.equal(proof.fixture, process.env.TEST_SCORER_PROOF);
  const b = await chromium.launch({ executablePath: process.env.CHROME });
  const page = await b.newPage({
    viewport: {
      width: [
        "retry",
        "cleanup",
        "large",
        "watch-upload",
        "two",
        "dual-active",
      ].includes(step)
        ? 390
        : 1280,
      height: 920,
    },
    serviceWorkers: "block",
  });
  const errors = [],
    posts = [],
    approvals = [];
  const lost = step === "single" || step === "new" || step === "two";
  if (lost) {
    let first = true;
    await page.route(
      base + "/api/cloud/" + (step === "single" ? "jobs" : "watch"),
      async (route) => {
        if (route.request().method() !== "POST" || !first)
          return route.continue();
        first = false;
        // Commit to the real scorer, then drop the response before the UI sees it.
        const response = await route.fetch();
        assert.equal(response.status(), 200);
        await route.abort("connectionreset");
      },
    );
  }
  page.setDefaultTimeout(5500);
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (r.method() === "POST") {
      posts.push(r.postDataJSON());
      approvals.push(r.headers()["idempotency-key"]);
    }
  });
  page.on("response", (r) => {
    if (r.status() >= 400 && r.url().includes("/api/"))
      errors.push(r.status() + " " + new URL(r.url()).pathname);
  });
  const button = (name) => page.getByRole("button", { name });
  const chooseProvider = async (name) => {
    await page.getByRole("combobox", { name: "Provider", exact: true }).click();
    await page.getByRole("option", { name, exact: true }).click();
  };
  const show = async () => {
    await page.waitForTimeout(350);
    assert.equal(
      await page.evaluate(() => document.body.scrollWidth),
      page.viewportSize().width,
    );
    if (process.env.SHOTS)
      await page.screenshot({
        path: process.env.SHOTS + "/api-" + step + ".png",
        fullPage: true,
      });
  };
  const queue = [
    "retry",
    "cleanup",
    "import",
    "single-upload",
    "watch-upload",
  ].includes(step);
  await page.goto(
    base +
      (step === "single"
        ? "/analyze?match=2026cur_qm1"
        : queue
          ? "/analyze#cloud"
          : "/admin"),
  );
  if (step === "large") {
    const keyboard = page.keyboard;
    await page.getByText("Available matches (103)").press("Enter");
    const list = page.getByRole("region", { name: "Available matches" });
    await list.focus();
    await keyboard.press("End");
    await list.getByText("2026cur_sf7m1").waitFor();
    await page.getByText("All delayed videos (6)").press("Enter");
    await page
      .getByRole("region", { name: "All delayed videos" })
      .getByText("2026cur_sf13m1")
      .waitFor();
    await button(/Existing \+ new/).press("Space");
    await page.getByPlaceholder("Choose an available GPU").press("ArrowDown");
    await page.getByRole("option").first().waitFor();
    await keyboard.press("Enter");
    const budget = page.getByLabel("Budget (USD)");
    await budget.fill("0.43");
    await page.getByText(/Set a budget of at least/).waitFor();
    assert.ok(await button("Review automation").isDisabled());
    await page
      .getByRole("checkbox", { name: /Allow local SAM/ })
      .press("Space");
    await budget.fill("3");
    await button(/Set budget for 103/).press("Enter");
    await page.getByText(/up to 103 matches/).waitFor();
    await show();
    await button("Review automation").press("Enter");
    await button("Back to settings").waitFor();
    await keyboard.press("Escape");
    await page.getByRole("dialog").waitFor({ state: "hidden" });
    assert.equal(posts.length, 0);
    await button("Review automation").press("Enter");
    await button(/Enable watch/).press("Enter");
    await keyboard.press("Enter");
    await page.getByText(/GPU or rate changed/).waitFor();
    await page.waitForFunction(
      () => document.activeElement.getAttribute("role") === "alert",
    );
    assert.ok(await button(/Enable watch/).isDisabled());
    assert.equal(posts.length, 1);
    assert.equal(posts[0].budget_cents, 4532);
    assert.deepEqual(errors.splice(0), ["409 /api/cloud/watch"]);
    await keyboard.press("Escape");
    await button("Refresh rates").click();
    assert.ok(await button("Review automation").isDisabled());
  } else if (step === "single") {
    await button("Process video").first().click();
    await chooseProvider("Vast.ai");
    await page.getByText(/Vast.ai cleanup requires/).waitFor();
    await button(/Rent RTX 4090/).waitFor();
    await chooseProvider("RunPod");
    await page.getByText(/RunPod Secure Cloud/).waitFor();
    await button(/Rent RTX 4090/).waitFor();
    await chooseProvider("Lambda Cloud");
    await button(/Rent A10/).waitFor();
    await page.getByText(/billing can continue past the timer/).waitFor();
    assert.equal(posts.length, 0);
    await chooseProvider("Jarvis Labs");
    await button(/Rent L4/).waitFor();
    await page.getByText(/Hub offline/).waitFor();
    await page.getByText(/46 min at 10 Mbps/).waitFor();
    await page.getByText(/11.6 Mbps per GPU/).waitFor();
    await show();
    assert.ok(await button(/Rent L4/).isDisabled());
    await page.getByRole("checkbox", { name: /Allow local SAM/ }).check();
    await button(/Rent L4/).click();
    assert.equal(posts[0].allow_local_sam3, true);
    await page.waitForURL("**/analyze?match=2026cur_qm1#cloud");
    assert.equal(posts[0].match, "2026cur_qm1");
    assert.equal(posts[0].minutes, 60);
    assert.deepEqual(posts[0].alongside, []);
  } else if (["new", "backfill", "exhausted"].includes(step)) {
    await page.getByText("Scored, awaiting video").waitFor();
    if (step === "new") {
      await chooseProvider("Lambda Cloud");
      await page.getByPlaceholder("Choose an available GPU").click();
      await page.getByRole("option", { name: /A10/ }).click();
      await page.getByRole("checkbox", { name: /Allow local SAM/ }).check();
      await button("Review automation").click();
      await page.getByText(/billing can continue past the timer/).waitFor();
      await button("Back to settings").click();
      assert.equal(posts.length, 0);
      await chooseProvider("Jarvis Labs");
    }
    if (step === "exhausted")
      await page.getByText("Compute allowance allocated").waitFor();
    if (step === "backfill") await button(/Existing \+ new/).click();
    await page.getByPlaceholder("Choose an available GPU").click();
    await page.getByRole("option").first().click();
    if (step === "backfill") await page.getByLabel("Budget (USD)").fill("0.44");
    assert.ok(await button("Review automation").isDisabled());
    await page.getByRole("checkbox", { name: /Allow local SAM/ }).check();
    await button("Review automation").click();
    await page.getByText("Authorize automatic rentals").waitFor();
    assert.equal(posts.length, 0);
    await show();
    await button(/Enable watch/).click();
    await button("Stop watching").waitFor();
    assert.equal(posts[0].authorize, true);
    assert.equal(posts[0].slots, 1);
    assert.equal(posts[0].allow_local_sam3, true);
    if (step === "new") assert.equal(posts[0].expected_watch_id, null);
    else assert.match(posts[0].expected_watch_id, /^[0-9a-f]{32}$/);
    assert.equal(posts[0].budget_cents, step === "backfill" ? 44 : 300);
    assert.equal(posts[0].backlog, step === "backfill");
    assert.equal(posts[0].offer.provider, "Jarvis Labs");
  } else if (step.endsWith("-upload")) {
    const bar = page.getByRole("progressbar", { name: "SAM 3 upload" });
    await bar.waitFor();
    await page.getByText(/43% .*MB read by SSH .*Mbps/).waitFor();
    assert.equal(
      await page
        .getByRole("progressbar", { name: "Tracking progress" })
        .count(),
      0,
    );
    await show();
  } else if (step === "import") {
    await page.getByText("Transfer finished. Saving replay locally.").waitFor();
    await page.getByText("Release confirmed").waitFor();
    assert.equal(await page.getByText("Open match →").count(), 0);
    await show();
  } else if (step === "reserved") {
    await page.getByText(/Check run · 2026cur_qm3/).waitFor();
    await page.locator(".watch-funds").getByText("$2.56").waitFor();
    await page
      .locator(".line")
      .filter({ hasText: "Queued or running" })
      .getByText("1", { exact: true })
      .waitFor();
    await show();
  } else if (step === "cap") {
    await page.getByText("Compute allowance allocated").waitFor();
    await page.locator(".watch-funds").getByText("$0.00").waitFor();
    await show();
  } else if (step === "retry") {
    await page.getByText(/Video retry 1 of 2/).waitFor();
    await page.getByText("Final label data received").first().waitFor();
    await show();
  } else if (step === "stop") {
    await page.getByText(/Imported matches/).click();
    await page.getByRole("link", { name: /2026cur_qm3/ }).waitFor();
    await show();
    await button("Stop watching").click();
    await button(/New videos only/).waitFor();
    assert.ok(posts[0].id);
  } else if (step === "cleanup") {
    await page.getByText(/Temporary key removal pending/).waitFor();
    await show();
    await button("Retry cleanup").click();
    await page.getByText(/Request sent/).waitFor();
  } else if (step === "two") {
    await button(/Existing \+ new/).click();
    await page.getByPlaceholder("Choose an available GPU").click();
    await page.getByRole("option").first().click();
    await page.getByRole("checkbox", { name: /Allow local SAM/ }).check();
    const parallel = page.getByRole("checkbox", {
      name: /Allow two simultaneous rentals/,
    });
    assert.equal(await parallel.isChecked(), false);
    await parallel.press("Space");
    const budget = page.getByLabel("Budget (USD)");
    await budget.fill("0.87");
    assert.ok(await button("Review automation").isDisabled());
    await budget.fill("0.88");
    await button("Review automation").click();
    const modal = page.getByRole("dialog");
    await modal.getByText(/Two simultaneous rentals/).waitFor();
    await modal.getByText(/23.1 Mbps combined/).waitFor();
    await modal.getByText(/\$0.88\/hr combined/).waitFor();
    assert.equal(posts.length, 0);
    await show();
    await button(/Enable watch/).click();
    await button("Stop watching").waitFor();
    assert.equal(posts[0].slots, 2);
    assert.equal(posts[0].budget_cents, 88);
  } else if (step === "reuse") {
    await button(/Existing \+ new/).click();
    await page.getByPlaceholder("Choose an available GPU").click();
    await page.getByRole("option").first().click();
    await page.getByRole("checkbox", { name: /Allow local SAM/ }).check();
    await page
      .getByRole("checkbox", { name: /Reuse GPUs between matches/ })
      .check();
    await page.getByRole("combobox", { name: "Maximum GPUs" }).click();
    await page.getByRole("option", { name: "4", exact: true }).click();
    await page.getByLabel("Idle minutes before release").fill("5");
    await page.getByLabel("Budget (USD)").fill("1.75");
    assert.ok(await button("Review automation").isDisabled());
    await page.getByLabel("Budget (USD)").fill("1.76");
    await show();
    await button("Dark mode").click();
    assert.equal(await page.getByLabel("Budget (USD)").inputValue(), "1.76");
    if (process.env.SHOTS)
      await page.screenshot({
        path: process.env.SHOTS + "/api-reuse-dark.png",
        fullPage: true,
      });
    await button("Review automation").click();
    const modal = page.getByRole("dialog");
    await modal.getByText(/4 simultaneous rentals/).waitFor();
    await modal.getByText(/\$1.76\/hr combined/).waitFor();
    await modal.getByText(/up to 5 minutes per gap/).waitFor();
    assert.equal(posts.length, 0);
    await button(/Enable watch/).click();
    await button("Stop watching").waitFor();
    assert.equal(posts[0].slots, 4);
    assert.equal(posts[0].reuse_gpu, true);
    assert.equal(posts[0].idle_minutes, 5);
    assert.equal(posts[0].budget_cents, 176);
  } else if (step === "dual-active") {
    await page.getByText(/2 of 2 automatic slots reserved/).waitFor();
    await page.getByText(/Check run · 2026cur_qm4/).waitFor();
    await page.getByText(/Check run · 2026cur_qm5/).waitFor();
    await show();
  } else if (step === "failed") {
    await page.getByText(/1 failed or need cleanup/).waitFor();
    await show();
  } else throw Error(step);
  if (lost) {
    assert.equal(posts.length, 2);
    assert.deepEqual(posts[0], posts[1]);
    assert.match(approvals[0], /^[a-z0-9-]{36}$/);
    assert.equal(approvals[0], approvals[1]);
  }
  assert.deepEqual(errors, []);
  console.log(step, "OK");
  await b.close();
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
