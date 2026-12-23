"use strict";
const $ = (id) => document.getElementById(id);
const token = location.hash.slice(1) || sessionStorage.getItem("session");
if (token) sessionStorage.setItem("session", token);
history.replaceState(null, "", "/");
const buttons = [...document.querySelectorAll("[data-mode]")];
const credentials = [...document.querySelectorAll("#keys input")];
const numericFields = ["port", "workers", "jobs", "chunk", "frame_workers"];
const fields = [...numericFields, "parallel_analysis", "reader", "profile", "runtime", "startup_updates"];
let data,
  mode,
  plan,
  saved,
  closed = false,
  sequence = 0,
  busy = false;
let state = { running: false, ready: false, task: "" };

async function api(action, body = {}) {
  const response = await fetch("/" + action, {
    method: "POST",
    headers: { "X-Launcher": token, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (response.status === 403) throw Error("Reopen the private link from the launcher.");
  const result = await response.json();
  if (!response.ok) throw Error(result.error);
  return result;
}

function settings() {
  const values = { mode };
  for (const id of fields) {
    values[id] = numericFields.includes(id) ? Number($(id).value) : $(id).value;
  }
  return values;
}

function apply(cfg) {
  mode = cfg.mode;
  for (const id of fields) $(id).value = cfg[id];
}

function dirty() {
  return JSON.stringify(settings()) !== saved || credentials.some((input) => input.value);
}

function element(tag, text, className = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = className;
  return el;
}

function controls() {
  const { running, ready, task, port, update_notice: updateNotice } = state;
  const blocked = busy || Boolean(task);
  $("updates").disabled = blocked || running || state.updated;
  $("update").disabled = blocked || running || dirty();
  $("update").title = dirty() ? "Save settings before updating" : "";
  $("release").hidden = !state.available && !updateNotice;
  $("notes").hidden = $("update").hidden = !state.available;
  $("releaseText").textContent = updateNotice || "";
  document.querySelector("section").inert = task === "update";
  if (state.available) {
    if (dirty()) $("releaseText").textContent = "Save changes before installing " + state.available;
    else if (!updateNotice) $("releaseText").textContent = "Parallax " + state.available + " is available";
    $("notes").href = "https://github.com/Paradox2102/frc-vision-scorer/releases/tag/v" + state.available;
  }
  if (state.updated) {
    document.querySelector("main").classList.add("updated");
    $("status").textContent = "Update installed";
    $("message").textContent = state.message;
    document.querySelectorAll("main button:not(#quit), input, select").forEach((el) => (el.disabled = true));
    $("quit").disabled = false;
    return;
  }
  const issues = !plan || plan.issues.length || plan.missing.length;
  $("quit").disabled = blocked || running;
  $("save").disabled = blocked || !plan || !dirty();
  $("launch").disabled = blocked || (!running && Boolean(issues || credentials.some((input) => input.value)));
  $("launch").classList.toggle("stop", running);
  $("launch").textContent = running ? "Stop" : "Launch Parallax";
  const inactive = blocked || running || !plan;
  $("check").disabled = $("rescan").disabled = $("clear").disabled = $("apply").disabled = inactive;
  $("install").disabled = $("repair").disabled = inactive || Boolean(plan.installation.blocked);
  $("models").disabled = inactive || Boolean(plan.install_issue || plan.missing.length);
  $("benchmark").disabled = inactive || Boolean(plan.benchmark_issue);
  $("open").hidden = !ready;
  if (ready) $("open").href = "http://127.0.0.1:" + port + "/";
  const tasks = {
    stop: "Stopping Parallax…",
    install: "Installing…",
    doctor: "Checking GPU…",
    models: "Testing models…",
    repair: "Repairing dependencies…",
    rescan: "Scanning hardware…",
    benchmark: "Running benchmark…",
    updates: "Checking GitHub…",
    update: "Downloading and installing…",
  };
  $("status").textContent =
    tasks[task] ||
    (running
      ? ready
        ? "Running on port " + port
        : "Starting Parallax…"
      : issues
        ? "Review setup"
        : dirty()
          ? "Unsaved changes"
          : "Ready to launch");
  $("task").textContent = state.message === updateNotice ? "" : state.message || "";
}

function renderSetup() {
  const { hardware: h, installation, tuning } = plan;
  $("updateHelp").textContent = {
    manual: "Use Check for updates when you’re ready.",
    check: "Check GitHub for a stable release each time this launcher opens.",
    install:
      "On opening, update this checkout and its model files to the latest stable release. Reopen after installation.",
  }[plan.settings.startup_updates];
  const missing = Object.keys(installation.tools).filter((name) => !installation.tools[name]);
  const info = [
    h.reason,
    h.cpu,
    h.driver && (h.system === "Darwin" ? "macOS " : "Driver ") + h.driver,
    h.free_vram != null &&
      !h.unified_memory &&
      (h.free_vram / 1024).toFixed(1) + " GiB GPU memory free at scan",
    installation.source,
    installation.blocked,
    ...Object.entries(installation.environments).map(([name, status]) => name + " · " + status),
    missing.length && "Missing tools · " + missing.join(", "),
    installation.weights.length
      ? "Missing weights · " + installation.weights.join(", ")
      : "Local model files present",
  ];
  $("setupInfo").replaceChildren(...info.filter(Boolean).map((value) => element("p", value)));
  $("repair").hidden = !Object.values(installation.environments).some((v) =>
    ["existing", "current", "outdated"].includes(v),
  );
  $("tuning").hidden = !tuning.saved && !tuning.candidate;
  $("apply").hidden = !tuning.candidate;
  $("clear").hidden = !tuning.saved;
  const result = tuning.candidate || tuning.active;
  $("tuningInfo").textContent = result
    ? (tuning.candidate ? "Suggested" : "Tuned") +
      " · " +
      result.frame_workers +
      " frame loader workers · parallel analysis " +
      (result.parallel_analysis ? "on" : "off") +
      (plan.settings.parallel_analysis !== "auto" || plan.settings.frame_workers
        ? " (manual choices take priority)"
        : "")
    : "Saved tuning is inactive for these settings.";
}

function seconds(value) {
  return value == null ? "—" : value.toFixed(2) + " s";
}

function provider(value) {
  return { vast: "Vast.ai", runpod: "RunPod", local: "Local", colab: "Colab", other: "Other" }[value];
}

function presetControls({ heading, head, body }, rows, selected) {
  const toolbar = element("div", "", "presetHeader");
  const filter = element("select", "");
  filter.setAttribute("aria-label", "Filter presets by runtime");
  filter.add(new Option("All runtimes", ""));
  for (const runtime of new Set(rows.map((r) => r.runtime))) {
    filter.add(new Option(runtime === "docker" ? "Docker" : "Native", runtime));
  }
  heading.replaceWith(toolbar);
  toolbar.append(heading, filter);

  // Keep the headings in place so sorting preserves keyboard focus.
  const items = rows.map((r, i) => ({ ...r, tr: body.rows[i] }));
  const collator = new Intl.Collator(undefined, { numeric: true });
  let ascending = true;
  function refresh() {
    for (const th of head.cells) {
      const active = th.cellIndex === selected;
      th.classList.toggle("selected", active);
      if (active) th.setAttribute("aria-sort", ascending ? "ascending" : "descending");
      else th.removeAttribute("aria-sort");
    }
    items.sort((a, b) => {
      const x = a.values[selected];
      const y = b.values[selected];
      // Missing readings stay below measured values in either direction.
      if (x == null || y == null) return Number(x == null) - Number(y == null);
      const order = typeof x === "number" ? x - y : collator.compare(x, y);
      return ascending ? order : -order;
    });
    for (const { tr, runtime } of items) {
      tr.hidden = Boolean(filter.value && runtime !== filter.value);
      for (const cell of tr.cells) cell.classList.toggle("selected", cell.cellIndex === selected);
      body.append(tr);
    }
  }

  for (const th of head.cells) {
    const button = element("button", th.textContent);
    button.type = "button";
    // Tab can otherwise leave a partially visible button behind the sticky GPU column.
    button.onfocus = () => {
      if (button.matches(":focus-visible")) button.scrollIntoView({ block: "nearest", inline: "nearest" });
    };
    button.onclick = () => {
      ascending = selected !== th.cellIndex || !ascending;
      selected = th.cellIndex;
      refresh();
    };
    th.replaceChildren(button);
  }
  filter.onchange = refresh;
  refresh();
}

function compareHardware() {
  const tables = $("tables");
  tables.replaceChildren();

  function table(title, description, columns, rows) {
    if (!rows.length) return;
    const scroll = element("div", "", "tableScroll");
    scroll.tabIndex = 0;
    const grid = document.createElement("table");
    grid.setAttribute("aria-label", title);
    scroll.append(grid);
    const head = grid.createTHead().insertRow();
    const body = grid.createTBody();
    columns.forEach((label) => {
      const th = element("th", label);
      th.scope = "col";
      head.append(th);
    });
    for (const values of rows) {
      const tr = body.insertRow();
      values.forEach((value, i) => {
        const cell = element(i ? "td" : "th", value);
        if (!i) cell.scope = "row";
        tr.append(cell);
      });
    }
    const heading = element("h3", title);
    tables.append(heading, element("p", description), scroll);
    return { heading, head, body };
  }

  const modes = buttons.map((button) => button.dataset.mode);
  const presets = data.references.map((r) => ({
    runtime: r.runtime,
    values: [
      r.gpu.replace(/^NVIDIA (GeForce )?/, ""),
      ...modes.map((m) => r.seconds[m]),
      r.peak_mib,
      r.runtime,
      provider(r.provider),
      r.cpus,
      r.version,
    ],
  }));
  const grid = table(
    "SAM 3 tracking presets",
    "Median tracking time for three runs on a 20 s single-camera clip at 5, 10 and 15 fps. Select a heading to sort. Peak MiB shows the largest PyTorch allocation. Apple Silicon reports omit this reading (—).",
    ["GPU", "Speed", "Balanced", "Detail", "Peak MiB", "Runtime", "Host", "CPUs", "Version"],
    presets.map(({ values }) =>
      values.map((v, i) => (i > 0 && i <= modes.length ? seconds(v) : v ?? "—")),
    ),
  );
  if (grid) presetControls(grid, presets, 1 + modes.indexOf(mode));
  else tables.append(element("p", "No valid preset reports in this checkout."));

  const replays = data.replays;
  table(
    "Curie QM8 · Analysis and camera workers",
    "Native Linux, Balanced at 10 fps. Analysis sums two 15 s clips with one worker. Tracking covers the first clip with analysis on. A dash means that worker count has no measured result.",
    ["GPU", "CPUs", "Analysis off", "Analysis on", "1 worker", "2 workers", "3 workers", "Host"],
    replays.map((r) => [
      r.gpu,
      r.cpus,
      ...r.analysis.map(seconds),
      ...r.tracking.map(seconds),
      provider(r.provider),
    ]),
  );
  table(
    "Curie QM8 · Two-match queue",
    "Time to finish both clips with parallel analysis. Workers show actual camera counts on clips B and A with two jobs. Overlap can delay the first result.",
    ["GPU", "CPUs", "Camera limit", "Workers B / A", "1 job", "2 jobs", "Time saved", "Peak GPU"],
    replays
      .filter((r) => r.queue)
      .map(({ gpu, cpus, queue: q }) => [
        gpu,
        cpus,
        q.limit,
        q.cameras[1],
        seconds(q.one),
        seconds(q.two),
        (q.saved * 100).toFixed(1) + "%",
        q.peak.toFixed(1) + " GiB",
      ]),
  );
  table(
    "Curie QM8 · One-minute clip",
    "One job with parallel analysis. Time to labels includes every stage. Team assignments varied across runs.",
    ["GPU", "CPUs", "Workers", "Tracking", "Time to labels", "Peak GPU"],
    replays.flatMap((r) =>
      r.minute.map((m) => [
        r.gpu,
        r.cpus,
        m.workers,
        seconds(m.tracking),
        seconds(m.labels),
        m.peak.toFixed(1) + " GiB",
      ]),
    ),
  );
  if (!replays.length) tables.append(element("p", "No valid replay trials in this checkout."));
  $("comparison").showModal();
  $("comparison").scrollTop = 0;
}

function render() {
  const { hardware: h, backend, env, reader, runtime, recommendations } = plan;
  renderSetup();
  $("device").textContent = h.gpu || "No GPU detected";
  const facts = {
    System: h.system + " " + h.arch,
    "GPU backend": backend,
    "GPU memory": h.unified_memory ? "Shared" : h.vram ? Math.round(h.vram / 1024) + " GB" : "Unknown",
    "Available CPUs": h.cpus,
    "System RAM": h.ram ? h.ram + " GB" : "Unknown",
    "Free disk": plan.disk + " GB",
  };
  $("facts").replaceChildren(
    ...Object.entries(facts).map(([key, value]) => {
      const row = element("div", "", "line");
      row.append(element("dt", key), element("dd", value));
      return row;
    }),
  );
  $("profileInfo").textContent = "Recommended · " + data.profiles[plan.recommended];
  $("runtimeText").textContent =
    runtime === "docker"
      ? backend === "ROCm"
        ? "Use Docker Compose with AMD ROCm on Linux. The local Gemma judge requires NVIDIA."
        : "Use Docker Compose with NVIDIA GPU access on Linux."
      : "Use Python environments in this checkout.";
  $("install").textContent = runtime === "docker" ? (plan.installation.pull ? "Pull image" : "Build image") : "Install";
  if (data.browser) {
    const port = plan.settings.port;
    $("tunnel").hidden = false;
    $("tunnel").textContent =
      "Using SSH? Forward the launcher on port " +
      location.port +
      " and the scorer on port " +
      port +
      ". If you change the scorer port, update the second -L in your SSH command.";
  }
  $("description").textContent =
    reader === "local"
      ? env.JUDGE_PHASE_EXCLUSIVE === "1"
        ? "Tracking unloads Gemma, so only one match can run at a time."
        : "Gemma stays loaded so one match can track while another runs analysis."
      : reader === "hosted"
        ? "One match can track locally while another runs analysis."
        : "Tracking runs on your computer. PARSeq reads digits after the match.";
  $("modeText").textContent = {
    speed: "Sample fewer frames to reduce work. Fast movements may be harder to follow.",
    balanced: "Use the standard tracking rate for most matches.",
    detail: "Sample more frames. Processing takes longer and accuracy gains vary.",
  }[mode];
  const example = plan.preset_reference;
  for (const button of buttons) {
    button.querySelector("small").textContent = example
      ? seconds(example.seconds[button.dataset.mode])
      : "";
  }
  $("timing").hidden = !example;
  if (example) {
    const match = example.same_gpu ? "Same GPU model" : "Profile example";
    const host = [match, example.gpu, provider(example.provider), example.cpus + " CPUs"].join(" · ");
    $("timing").textContent = host + ". Median for one camera tracking a 20 s synthetic clip.";
  }
  $("reader").options[1].disabled = backend !== "CUDA";
  $("readerText").textContent =
    reader === "local"
      ? "Local Gemma checks live reads and lineups. PARSeq reads digits after each match."
      : reader === "hosted"
        ? "Hosted Jev checks live reads and lineups. PARSeq stays local."
        : "Automatic mode never enables a paid service.";
  $("rate").textContent = env.SAM3_TRACK_FPS + " fps";
  $("workers").options[0].text = "Auto · " + recommendations.workers;
  $("jobs").options[0].text = "Auto · " + recommendations.jobs;
  $("parallel_analysis").options[0].text = "Auto · " + (recommendations.parallel_analysis ? "On" : "Off");
  $("environment").textContent = Object.entries(env)
    .map(([k, v]) => k + "=" + v)
    .join("\n");
  for (const input of credentials)
    input.placeholder = plan.credentials[input.id] ? "Configured · leave blank to keep" : "Enter key";
  $("notices").replaceChildren(
    ...[...plan.issues, ...plan.missing, ...plan.notes].map((x) => element("p", x, "warning")),
  );
  controls();
}

async function preview() {
  const id = ++sequence;
  plan = null;
  $("message").textContent = "";
  for (const b of buttons) b.setAttribute("aria-pressed", String(mode === b.dataset.mode));
  controls();
  try {
    const result = await api("preview", { settings: settings() });
    if (id === sequence) {
      plan = result;
      render();
    }
  } catch (e) {
    if (id === sequence) $("message").textContent = e.message;
  }
}

function confirmAction(title, prompt, yes) {
  $("title").textContent = title;
  $("prompt").textContent = prompt;
  $("yes").textContent = yes;
  const dialog = $("confirm");
  dialog.returnValue = "cancel";
  dialog.showModal();
  return new Promise((resolve) => {
    dialog.onclose = () => resolve(dialog.returnValue === "yes");
  });
}

async function update() {
  const previous = state;
  state = await api("status");
  $("results").querySelector("summary").textContent = state.report_title || "Check results";
  if (JSON.stringify(previous.report) !== JSON.stringify(state.report)) {
    $("results").hidden = !state.report.length;
    $("checks").replaceChildren(
      ...state.report.map(({ name, status, detail }) => {
        const row = element("p", "", status);
        row.append(element("strong", name + " · " + status), document.createTextNode(detail));
        return row;
      }),
    );
  }
  controls();
}

async function finished(action) {
  if (state.updated || action === "updates" || action === "update") return;
  await preview();
  $("results").open = Boolean(state.report.length);
  if (state.report.length || state.message) $("report").scrollIntoView({ block: "nearest" });
}

async function run(action) {
  if (busy) return;
  busy = true;
  controls();
  try {
    if (
      action === "update" &&
      !(await confirmAction(
        "Install Parallax " + state.available + "?",
        "This updates the entire checkout and downloads changed model files. Stop any other scorers using this folder. After installation, reopen the launcher and check dependencies.",
        "Download & install",
      ))
    )
      return;
    if (
      action === "stop" &&
      !(await confirmAction("Stop Parallax?", "All active matches will be interrupted.", "Stop"))
    )
      return;
    if (
      action === "install" &&
      !(await confirmAction(
        plan.runtime === "docker" ? "Install Docker image?" : "Install missing components?",
        plan.runtime === "docker"
          ? "Install the " + plan.backend + " image and download missing Git LFS models. This can use tens of GB. The container will have access to this checkout, including .env."
          : "Download missing Git LFS models and create missing Python environments. This can use tens of GB. Existing environments are kept.",
        $("install").textContent,
      ))
    )
      return;
    if (
      action === "repair" &&
      !(await confirmAction(
        "Repair dependencies?",
        "This reapplies the selected package versions in the checkout’s existing Python environments. Packages may be upgraded or downgraded. Your credentials and match data stay in place.",
        "Repair",
      ))
    )
      return;
    if (
      action === "benchmark" &&
      !(await confirmAction(
        "Benchmark this system?",
        "Measure the local bumper detector, SAM 3 frame loading and HUD drawing using generated frames. Run with the GPU idle. You can review the results before applying them.",
        "Run benchmark",
      ))
    )
      return;
    if (
      action === "models" &&
      !(await confirmAction(
        "Test model inference?",
        "This may download gated model weights and will use the GPU. It makes no hosted reader calls.",
        "Test models",
      ))
    )
      return;
    const cfg = settings();
    const body = { settings: cfg };
    if (action === "update") body.version = state.available;
    if (action === "save")
      body.keys = Object.fromEntries(credentials.filter((el) => el.value).map((el) => [el.id, el.value]));
    const result = await api(action, body);
    if (action === "apply" || action === "clear") {
      plan = result;
      render();
    } else if (action === "save") {
      saved = JSON.stringify(cfg);
      credentials.forEach((el) => {
        el.value = "";
      });
      plan = result;
      render();
      $("message").textContent = "Saved for the next launch in all interfaces.";
    } else {
      $("message").textContent = action === "start" ? "Keep the launcher open while scouting." : "";
    }
    await update();
    if (!state.task && ["install", "repair", "rescan", "doctor", "models", "benchmark", "updates", "update"].includes(action))
      await finished(action);
  } catch (e) {
    $("message").textContent = e.message;
  } finally {
    busy = false;
    controls();
  }
}

async function init() {
  data = await api("load");
  $("version").textContent = data.version;
  $("quit").hidden = !data.browser;
  $("quit").onclick = async () => {
    if (
      dirty() &&
      !(await confirmAction("Discard changes?", "Your unsaved preferences will be lost.", "Quit"))
    )
      return;
    try {
      await api("quit", { settings: {} });
      closed = true;
      document
        .querySelector("main")
        .replaceChildren(element("header", "Launcher closed. You can close this tab."));
    } catch (e) {
      $("message").textContent = e.message;
    }
  };
  $("profile").add(new Option("Automatic", "auto"));
  for (const [id, label] of Object.entries(data.profiles)) $("profile").add(new Option(label, id));
  for (let i = 1; i <= data.max_jobs; ++i) $("jobs").add(new Option(String(i), String(i)));
  apply(data.settings);
  saved = JSON.stringify(settings());
  fields.forEach((id) => {
    $(id).oninput = preview;
  });
  buttons.forEach((b) => {
    b.onclick = () => {
      mode = b.dataset.mode;
      preview();
    };
  });
  $("database").onclick = compareHardware;
  $("keys").onsubmit = (e) => e.preventDefault();
  credentials.forEach((input) => {
    input.oninput = () => {
      $("message").textContent = credentials.some((el) => el.value) ? "Save the keys before starting." : "";
      controls();
    };
  });
  $("reset").onclick = () => {
    apply(data.defaults);
    preview();
  };
  $("launch").onclick = () => run(state.running ? "stop" : "start");
  for (const [id, action] of Object.entries({
    updates: "updates",
    update: "update",
    check: "doctor",
    install: "install",
    models: "models",
    repair: "repair",
    rescan: "rescan",
    benchmark: "benchmark",
    apply: "apply",
    clear: "clear",
    save: "save",
  })) {
    $(id).onclick = () => run(action);
  }
  await update();
  if (!state.updated) await preview();
  async function poll() {
    if (closed) return;
    try {
      const last = state.task;
      if (!busy) await update();
      if (last && !state.task) await finished(last);
      setTimeout(poll, 1100);
    } catch {
      $("status").textContent = "Launcher disconnected";
      $("message").textContent = "Reopen Parallax Launcher to continue.";
      document.querySelectorAll("button").forEach((b) => {
        b.disabled = true;
      });
    }
  }
  await poll();
}
init().catch((e) => {
  $("status").textContent = e.message;
});
