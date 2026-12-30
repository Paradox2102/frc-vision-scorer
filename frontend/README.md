# Parallax workspace

Use Node 24. From this directory run `npm ci`, `npm run build`, `npm run check` and `npm test`.
Start or restart the Python scorer after the first build. FastAPI serves the
TanStack Start SPA at `/` with the same API origin and WebSocket connection.
The built app includes Matches at `/`, Scouting at `/scouting`, Calibration
at `/calibrate`, Scorer at `/analyze` and Admin at `/admin`. These pages share a Blue Alliance
event picker. Choose a competition year, search by name, location or event
key, then select **Load event** to change the server's active event.

Studio uses the original Parallax wordmark and icons from `web/static/brand`. On first visit Studio follows your device theme. Use the moon or sun in the header to switch between dark and light mode. This browser remembers the choice for this scorer address and shares it across Studio tabs.

The camera editors, live job monitor and detailed scouting panels reuse
the original interactive controls. The full original pages remain available
at `/calibrate/classic`, `/analyze/classic` and `/scouting/classic`.
Without a frontend build, the original scorer remains the home page.

### Cloud controls

Open **Scorer → Process video** for a Blue Alliance recording. Compare Jarvis Labs and Lambda Cloud by switching providers. Check the hourly rate, provider, full match or autonomous scope and timer before approving. Opening the dialog does not rent a GPU. **Run locally**, custom links and uploads use the local scorer. See [GPU runs](../deploy/runpod/JARVIS.md) for prerequisites.

**Watch event** or **Admin** opens automatic processing. Confirm the cameras first. Choose **New videos only** to skip eligible recordings already present at activation or **Existing + new videos** to include the backlog. The feed checks every two minutes for scored matches with six roster entries and a YouTube recording. Completed local matches are skipped. Approval covers one GPU at a time by default. An explicit two-slot approval allows two concurrent rentals under the same total starts and compute limits. Each start consumes a full timer's allocation. The budget shortcut only fills the field. Review and confirm separately. Storage, rounding and release delays can increase charges.

For sequential reuse across arriving videos, choose **Reuse GPUs between matches**. Choose one to four GPUs and 0–30 idle minutes. The allowance counts rentals. Setup and all matches share the same deadline. The GPU runs view shows idle time, transfers and individual imports. See [reuse and recovery](../docs/cloud-reliability.md#reuse-gpus-between-matches).

Keep the scorer running and the computer awake. **Stop watching** cancels waiting watch jobs. Active jobs continue until stopped separately. Check **GPU runs** at `/analyze#cloud` even after a restart. Open individual imported replays during a session. A busy local scorer retries a downloaded import automatically after release. **Retry import only** never opens a new rental. Failed or cancelled automatic jobs stop the watch. **Review & retry** returns to match setup without authorizing another rental. If cleanup blocks the queue, check the provider and use **Retry cleanup**. Verify release.

### Isolated browser regression

After building, run `npx playwright install --only-shell chromium` and `node cloud.browser.cjs`. The Node and Python CI tests share the same Chromium version. Optionally set `CHROME` to an existing Chromium executable and `SHOTS` to an existing screenshot directory. The test intercepts requests and serves the built client with synthetic data. It checks single-match queue approval, duplicate blocking, both watch scopes, stop and cleanup requests, and desktop and phone layouts. No scorer, credentials or live capacity are required.

For matches with several completed replays, Studio uses Scouting’s preferred replay by default. History links preserve a specific run with `?match=KEY&replay=ID`. Other runs can be viewed as annotated video without borrowing the preferred run’s timing or grades.

For a processed match, playback uses source video seconds and maps the
HUD through each saved frame's source frame number and the source FPS.
During a gap the original recording continues. The last observed OCR
score may lag the broadcast. Final uses TBA alliance scores. Per-team
shooting volleys, passes, points and phase grades are estimates.

To verify with Curie Qualification 8 loaded, open
`/?match=2026cur_qm8&team=6773` and toggle Annotated. Source 9.0 s
corresponds to HUD 4.5 s. At 30.8 s the broadcast fills the tracking gap.
Source 114.4 s corresponds to HUD 109.5 s. Select the 1:59 commentary cue
and verify audio continues when switching views. Final should read 443–264.

### Scouting charts

Open `/scouting` and choose an event and team. The [FRC Vision Scout dashboard](https://github.com/jonathannorris/frc-vision-scout/blob/main/dashboard/README.md) inspired the match distributions, side-by-side bars and zone breakdown. The charts use Parallax’s local metric records, field geometry and replay links.

- Expand the count below **Scouting** to compare this scorer’s saved schedule with the matches used for charts. It lists missing replays, skipped replays and partial match clocks. Reruns count once. Individual statistics may have fewer observations.
- **Box plot** shows one dot per measured match. Whiskers reach the lowest and highest values, including extremes. The line inside the box is the median. The box edges are the 25th and 75th percentiles, linearly interpolated between sorted observations. A single match shows one dot. Two or three measurements get a small-sample warning. Select a team to read exact values below the chart. The right column shows the current sort statistic. The default is the saved event measure, which can pool tracked seconds, shots or cycles. Missing observations have no dot.
- **Compare teams** adds up to three teams to the selected one. Each measure shares a scale with the other teams in its chart. The line marks the median of available team values across the event. **Copy link** includes the selected teams, event, view, measure and scope. **Table** keeps the sortable event totals. Commentary uses event counts only.
- Pick a team measure to see its matches. The default scoring bars split estimated hub points into auto and teleop. Select a bar to open its replay. With six or more measured qualifications, the scoring view compares equally sized first and last groups, dropping the middle match for odd counts. **All events** groups matches by event and compares the earliest and latest dated events that have measurements and counted matches.
- **Time in each zone** follows the same match and phase filters as the heatmap. The two alliance zones use the near faces of the hubs in the 2026 field model. The middle includes the barriers. The denominator is tracked time, so gaps do not imply the robot stayed still.

Classic charts and corrections remain at `/scouting/classic`. Run `node scouting.browser.cjs` after building for an isolated comparison, mobile layout and replay link check.

### Position evidence in a completed replay

Choose a team below the video. The strip follows source time and uses the saved replay's sample grid. A measured sample has a unique visible position with a machine-confirmed team label. Tentative ID means a visible track without that confirmation. Estimated includes coasting and explicitly estimated positions, even when identity is uncertain. Unknown means there is no unique usable position for the team. Missing labels do not establish inactivity, absence or a stationary robot. White breaks represent unsampled time. Counts cover the whole processed recording, including lead-in, and do not estimate accuracy.

The longest measured run and longest unknown gap buttons pause on the first sample. When there are only tentative IDs, inspect the longest tentative run instead. Where a source broadcast and timestamped actions are available, the next action button plays two seconds of context. The playback and robot scoring tables use a dash where there is no positive attribution. A dash cannot distinguish no activity from a missed detection. Official alliance scores remain separate.

The panel is omitted if the saved replay lacks compatible states or timing. It uses the replay's recorded labels, with no overlay from experimental offline trajectories. No extra API endpoint or model run is required. Run the portable cases with `npm test`. On the private pilot checkout only, `node review.browser.cjs` uses Playwright and H.264 Chromium with the saved Flagstaff QM32 video and capture. It intercepts browser requests, stubs the event and ratings envelopes, checks three real seeks, then uses a separate synthetic action to test cross-team attribution and removes robot records to check legacy playback. Keep optional screenshots private.

### Test the Studio and scorer together

The opt-in integration test uses the scorer environment, Node 24, Playwright, Chromium and a built Studio client. From the repository root run

```sh
STUDIO_BROWSER=1 HF_HUB_OFFLINE=1 YOLO_OFFLINE=true .venv/bin/python -m pytest -q tests/test_studio_cloud.py
```

Set `STUDIO_DIST` to an isolated built client directory containing `_shell.html` and `assets` to leave the live build alone. The test uses the same optional `SHOTS` directory and `CHROME` executable as the other browser checks. It starts a temporary loopback server, verifies the fixture identity, and exercises Studio against real FastAPI routes and a temporary scorer database. The existing offline fixture supplies event rows, calibration approval, video preparation, provider operations and a synthetic transfer archive. Tests drive dispatch and watch polls explicitly. The worker imports the archive through the normal importer. No real GPU, provider calls, camera checks, inference, playback quality assessment or billing occur.

**Match feed** lists all available videos, including those skipped by a new-only watch. **Next in line** uses the watch's pending list. **Scored, awaiting video** means the feed has a final score and roster but no usable recording yet. A queued **Video retry** has an approved job already and is waiting for a download before any rental. Unallocated funds reflect reserved starts and higher reported charges. Charges can arrive later. Failed jobs and incomplete cleanup require review. Final label data received means the replay contains a label summary. It does not assess identity accuracy.

### Event watch recovery and operator checks

Open **Admin → Event watch** or **Scorer → Watch event**. Expand **Available matches** and **All delayed videos** to inspect later playoff recordings. With the keyboard, use Enter on the heading, then Tab into the list and End to jump to the last group. **Set budget for …** changes the draft allowance only. Review the event, scope, rate, timeout and start count before selecting **Enable watch**. Escape returns to settings before submission.

If another tab changed the watch or authorization failed, close the review and check status before trying again. Refresh rates and reselect the GPU after a quote change. **Status unknown** does not mean rentals have stopped. Retry status and check GPU runs before submitting elsewhere. The watch waits for the queue to clear before adding work. A delayed video keeps its reservation and is excluded from queue numbering until eligible for retry. A stopped watch does not terminate already running jobs.

Run `node cloud.browser.cjs` from the built frontend with Playwright to check unavailable inventory, failed feed/status/queue reads, partial calibration, stale approval, double submission and restart navigation. The scorer integration test above also exercises a 109-match mobile feed with 96 qualifications and 13 playoff matches, six delayed videos, keyboard navigation, an insufficient allowance and a changed price during a repeated Enter keypress. It requires a single rejected request and no dispatch for that approval.

Studio reads the selected provider's timeout options before presenting approval. Refresh rates after configuring a guard. A missing capability endpoint or unavailable guard blocks paid submission. Deploy the backend and built client together. No local run or alternative provider is selected automatically.

Studio retries one lost approval response immediately using the same idempotency key and unchanged payload. It does not retry explicit server rejections. After an unresolved response, check runs and the event watch before opening a new dialog. The browser keeps pending keys in memory only. See [the approval API](../docs/cloud-reliability.md#reliable-approvals) for replay and restart behavior. The isolated integration test drops the first successful response for both routes and verifies the matching retry created only one approval.

### SAM 3 download check and fallback

Both **Process video** and **Event watch** require the worker to check the model download before renting. Leave **Allow local SAM 3 upload** off to stop before rental when the check fails. Enable it only if the scorer has sufficient upstream bandwidth and paid transfer time is acceptable. For a watch the choice applies to each future rental. A download that fails on the GPU after a successful check can still incur charges.

**GPU runs** shows the latest local upload percentage, decimal MB read by SSH and Mbps separately from tracking. Wait for checksum verification before treating the model as transferred. The browser integration test uses a synthetic file and local subprocess for both a single match and a delayed event video. The worker test matrix also rejects incorrect metadata, short or mismatched samples, redirects and failed checksums without contacting a real provider.
