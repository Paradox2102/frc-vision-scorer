# Cloud scouting backend

The local scorer owns dispatch. Closing the browser leaves the approved queue running. Keep the scorer online and awake. Use the configured checkout and restart only when idle to load backend changes.

## Competition operator quick start

Open **Admin → GPU accounts** to [configure Jarvis Labs, Lambda Cloud, Vast.ai or RunPod](../deploy/runpod/JARVIS.md#provider-setup). Saving a key or checking access does not approve a rental.

1. Load the event and confirm the cameras in **Calibration**. Keep the scorer host on power, awake, online and running Parallax. Closing Studio is fine. Sleeping the host or closing its lid can interrupt polling, transfers and cleanup. A detached job’s sleep inhibitor does not cover the wait between matches.
2. For one match, open **Scorer**, select the match and **Blue Alliance** recording, then **Process video**. Check full match versus autonomous, provider, GPU, current price and timer. **Rent … & process** or **Queue …** authorizes that run. Leave local upload off unless you have enough upstream bandwidth and accept setup time on the rental. Custom links and uploads use the local scorer.
3. For an event, open **Admin → Event watch**. **Existing + new videos** backfills available unprocessed matches. **New videos only** skips videos already eligible at approval, including later metadata corrections to those matches. Earlier scores whose recordings first arrive after approval can qualify. Newly scheduled playoffs and finals appear as their results and videos arrive. Choose provider, rate, timer, duration and allowance, then **Review automation** and **Enable watch**.
4. Check **GPU runs** for progress, final replay and release. A corrected link or score updates match metadata without automatically paying for another analysis of a completed match. Review cached footage before deliberately reprocessing a changed recording. By default the watch handles one match at a time. **Allow two simultaneous rentals** lets a second match start while the first is running. Check the combined hourly rate and upload requirements in the confirmation. Both use the same allowance. Parallel starts can spend it faster and can both incur charges before either result arrives. When match cadence exceeds capacity, a backlog still forms. Allow time after finals for it to drain.
5. Allowances apply per watch. There is no midnight reset or automatic provider switch. For separate daily caps, stop or exhaust the first watch, check outstanding runs and approve a new watch with backfill. **Stop watching** cancels waiting automatic retries. Use **GPU runs** to stop active work and verify provider release. After a failure check cleanup before approving another paid attempt. After an outage inspect the provider directly for running resources and temporary keys.

### Choose a GPU by region and model

Both **Process video** and **Event watch** start with the selected provider. **Preferred region** starts from the browser time zone where recognized. Studio saves a choice in this browser. Choose **Anywhere** to sort by price worldwide. Otherwise Studio looks in the preferred region first, then nearby regions, then the remaining locations. Geography is approximate. Studio uses provider location labels and does not measure latency. Within each group it prefers lower hourly rates.

**GPU model** shows the worldwide range for each model, memory size and purchase option. Select one to see the current best location. **Max / hour** defaults to that location’s rate rounded up to the nearest thousandth. When prices vary you can change it within the displayed range. A lower limit can make another region the best match. A higher limit can make more locations available to a pool. The watch reserves its allowance at the maximum rate. Vast.ai transfer fees are extra. The confirmation shows separate limits for incoming and outgoing data based on the eligible offers.

Before dispatch Studio checks fresh inventory. If the selected region is full, each slot can use a different location within the approved limits. A worker rechecks again before the paid request. It can replace a vanished offer with an eligible one. If no offer qualifies, queued work waits for capacity. Losing all eligible offers during final setup fails that start before renting. Previously approved exact quotes stay pinned. **GPU runs** shows the actual location and price once assigned.

### Reuse GPUs between matches

Enable **Admin → Event watch → Reuse GPUs between matches** after selecting an offer. The default is one reusable GPU and ten idle minutes when this option is enabled. Choose up to four GPUs and zero to thirty idle minutes. Set zero to drain the current backlog and release immediately when no work remains. The switch starts off and prior approvals keep their original behavior.

Each rental runs one match at a time. The watch starts with zero instances, offers ready work to idle instances first, and can acquire more as the backlog grows. Each new instance reserves a full timer. For example, a four-GPU limit at $0.44/hour and 60 minutes requires at least $1.76 of compute allowance. Four starts can cover more than four matches. Idle minutes are billed, and the allowance does not guarantee a final provider bill.

The first match stages the scorer, models, recording and event data. Later matches send the next recording, current roster and calibration and reload the event on the running scorer. This avoids provisioning and downloading the models again. Individual models may still reload into GPU memory. The local worker downloads each replay before moving on and starts its import independently. Imported replays are available while the rental continues.

The rental timer includes preflight, setup, transfers, scoring and idle time. It never resets for a new match. The worker leaves at least five minutes or 120% of its slowest completed match plus one minute, whichever is larger, before starting more work. This estimate cannot guarantee completion. With a 60-minute native Jarvis limit, two 35-minute matches will still require separate rentals. **Stop watching** prevents further assignments. Idle instances drain, and a running match may finish. To interrupt a rental use **Scorer → GPU runs** and verify release.

### Duplicate and import recovery

The last check before a paid watch start uses the same full-match completion rule as the feed. A locally completed match becomes **Skipped** without consuming a start. Autonomous-only runs still allow full-match processing. A delayed video on an already rented GPU returns to the feed for preflight on a later poll.

When a local analysis blocks import, **Waiting for local scorer** preserves the archive after release and retries every 30 seconds. **Retry import only** also handles released downloads after an import failure, without provisioning a GPU. Repair invalid inputs before retrying. Already published replays are recognized by their verified recording, run metadata and database entry. A stopped watch stays stopped.

### Studio walkthrough

These screenshots use example data. Check current rates and calibration in your own event before approving a run.

| Before dispatch | During and after processing |
| --- | --- |
| [Select a match](assets/studio/matches.png) and [check the cameras](assets/studio/calibration.png) | [Monitor GPU runs](assets/studio/queue.png) through final labels and provider release |
| [Review a manual queue](assets/studio/single.png) or [configure an event watch](assets/studio/admin.png) | [Inspect gaps in position evidence](assets/studio/position.png) and [compare teams](assets/studio/scouting.png) |

## Local API

Use same-origin JSON requests from the local scorer. All paths below start with `/api/cloud`. Provider credentials stay on the scorer.

| Request | Contract |
| --- | --- |
| GET `/accounts` | Credential sources and local Jarvis setup status. No keys or provider calls. |
| POST `/accounts/{slug}` | Use `jarvis`, `lambda`, `vast` or `runpod`. Send action `save` with a key, `check` for read access or `remove` to delete a local override. |
| GET `/model-preflight` | Local file metadata only. Reports `blocked` (weights or checkpoint), `weights_bytes`, nullable `checkpoint_bytes`, `offline`, `cache_ready` and `local_timeout` in seconds. No Hub lookup, provider call, credentials or file locations. |
| GET `/timeouts?provider=Jarvis%20Labs` or the equivalent for `Lambda%20Cloud`, `Vast.ai` or `RunPod` | Returns minute lists `jobs` and `watch` and a guard type. Native Jarvis permits 45 or 60 minutes manually and 60 for a watch. External guards and other providers permit 90 and 120 as well. Unconfigured Jarvis returns empty lists. No account identifier or network request is needed. |
| GET `/offers?provider=Jarvis%20Labs` or the equivalent for `Lambda%20Cloud`, `Vast.ai` or `RunPod` | For a pinned quote send the offer unchanged. Add `&preferred=US%20West` or another region to get ranked rows annotated with `area`. To allow fallback, omit `area` and `available`, set `flexible: true`, use the preference as `region` and set `rate` and any per-GB fields to their approved ceilings. All other quote fields stay fixed. |
| POST `/jobs` | Send `match`, `offer`, `minutes` and optional `more`, `slots`, and sorted active IDs in `alongside`. Manual submissions accept up to 20 distinct open matches and one or two slots. Native Jarvis accepts 45 or 60 minutes. |
| GET `/jobs` | Newest first. Terminal stages are `Complete`, `Failed`, `Cancelled` and `Skipped`. Inspect `reason`, `retry_after` (Unix seconds), `video_retries`, `failed_at`, `released` and `key_pending`. Successful jobs or pool tasks expose `replay`, `final_labels` and `inference` (seconds to final output). Fetch the replay at `/api/replays/{replay}`. |
| POST `/jobs/{id}/import` | Retry a downloaded archive after confirmed release and key cleanup. This path cannot rent a GPU. |
| POST `/jobs/{id}/stop` | Send an empty JSON object. Cancel a waiting job, request worker cancellation or retry cleanup of a job in `Cleanup required`. |
| GET `/watch/{event}/preview` | `ready` and `processed` are counts. `supports_reuse` advertises session support. `eligible`, `queued` and `waiting_video` are match key arrays. The last contains scored matches with rosters awaiting usable YouTube metadata. |
| POST `/watch` | Send `event`, `offer`, `authorize: true`, integer `budget_cents`, `hours` (6, 12, 24, 48 or 72), `minutes` (60, 90 or 120, native Jarvis 60 only), `backlog` (default false) and `slots` (1 by default, 2 with explicit approval and enough allowance for two timers). With `reuse_gpu: true`, choose 1–4 slots and an integer `idle_minutes` from 0 to 30 (default 10). Load the event and review calibration first. |
| GET `/watch` | Check `enabled` before assuming a policy exists. Includes `id`, `event`, `message`, `expires`, `pending`, `waiting_video`, `active` (one key for older clients), `in_flight` (current match keys including waiting retries), `idle`, `reserved_slots`, `slots`, `submitted` (reservations), `completed` (matches), `failed`, `cancelled`, `replays` (match key to replay ID), `limit`, `reserve_cents`, `remaining_cents` and `reported` (sum of available provider costs in currency units). |
| POST `/watch/stop` | Send the current watch `id`. Stops new starts and cancels waiting retries. A rental already submitted can finish. Use the job stop endpoint to cancel it. |

## Model transfer and setup

Cloud jobs explicitly select SAM 3 to match the GPU planner and the staged checkpoint. Normal jobs inherit whole-match scoring from the worker. The separate throughput benchmark disables whole-match scoring to preserve comparability with earlier runs.

Studio checks required model file sizes and the local SAM 3 configuration before offering a paid run. The UI and the worker use the same list, including the current main and corner detectors, the local judge adapter and the fuel models. Missing weights, Git LFS placeholders, unreadable explicit checkpoints or an incomplete offline cache block Studio approval. Restore Git LFS files in the checkout running Studio with `git lfs pull`, then refresh rates. An online cache miss can still resolve during worker preparation before rental. The local check cannot validate gated model access, remote connectivity, the actual upload speed, checkout packaging or model integrity. The worker checks the staged bundle again before renting.

If a single match fails during processing, Studio checks the remote job record once more before releasing the machine. This catches errors that occur before the first progress update. **GPU runs** displays a local description in `scorer_error` without copying raw remote messages. When the overall timer stops the worker, `timed_out` is true. Allow time for setup, scoring and replay transfer when choosing the limit. A rental that stops before transfer finishes can still incur charges.

Before calling the provider to create an instance, the worker matches the local checkpoint SHA-256 against the Hub metadata, requests the first 64 KiB of the signed HTTPS object from the scorer and checks the returned bytes and reported object size. Redirects and mismatches fail the check. The URL stays in memory and is passed by SSH stdin. The GPU still verifies the full SHA-256 before starting the scorer. A successful local probe does not guarantee GPU network access or a valid link after a long delay.

The GPU downloads SAM 3 while the installer downloads its dependencies. A download attempt can take up to 15 minutes within the overall job deadline. The transfer stops if it stays below 32 KiB/s for a minute. Up to two retries are available for transient failures during the first 90 seconds. The worker records a local diagnostic in `sam3_download_error` on failure, without exposing the signed link or the remote error text.

Both `POST /jobs` and `POST /watch` accept optional `allow_local_sam3: true`. Omission disables the fallback, including for older waiting jobs. If the probe fails without permission the worker fails before creating the rental. A watch stops on that failure. If a later GPU download fails without permission the worker releases the rental, which may have accrued charges. Explicit permission allows local upload in either case and applies to each rental under that submission or watch. A watch probes independently for each job. Stop and review a new watch to change permission.

The local transfer runs **after rental starts**. Its 2,400-second timeout is independent of the overall job deadline. A 3.45 GB checkpoint at a steady 10 Mbps takes approximately 46 minutes before network overhead. A longer job timeout alone cannot fix this. Restore Hub access in the scorer environment or use a faster upstream link before approving another rental. Allow extra bandwidth for other model files, video and simultaneous rentals.

The job record exposes `sam3_probe` as `verified` or `unavailable`. During local transfer the worker samples the file offset consumed by SSH about once per second. `sam3_bytes` and `sam3_total` are bytes and `sam3_mbps` is the latest interval rate in decimal megabits per second. SSH buffering can move the read position ahead of remote writes. At 100% wait for `sam3_verified`, which requires successful remote checksum verification. Cancellation and transfer timeout terminate the local SSH child and trigger the normal release path.

GPU runs shows transfer time since `upload_start`, including overlapping setup, and the remaining overall timer where `deadline` exists. The preparation timer starts at dispatch, earlier than rental. `upload_end` records input transfer completion. `processing_start` marks remote scorer invocation, not proof that a model has processed a frame. Only a reported progress value during processing produces a tracking bar. Failures identify the last worker stage. A failure during local transfer alone does not establish a timeout. Check release and key cleanup separately. If a release retry succeeds and all replays finish importing, Studio can show **Cleanup recovered**. A watch stopped for cleanup stays stopped. Review the provider and approve a new watch to continue.

## Reliable approvals

Studio sends a new `Idempotency-Key` header for each approved `POST /jobs` or `POST /watch`. Use a random UUID and retain the original payload for a retry. Valid keys contain 1–128 ASCII letters, digits, periods, hyphens, underscores or colons. For watch creation include `expected_watch_id` from the reviewed `GET /watch`, even for stopped or expired watches. Use JSON null when no watch has existed. For keyed requests omission means null. Legacy clients can omit both fields and still receive checks against changes during submission. They cannot recover a lost response by key or protect a snapshot taken before submission.

After an accepted request, the same key and JSON body return the original job's current state or the original watch's current state without dispatching again. Object field order is immaterial. The response can be terminal, stopped or expired. Reusing a key with another route or payload, referencing a replaced watch, or replaying an interrupted submission without a published target returns HTTP 409. Refresh status and review before any new authorization. Failed validation alone does not consume a key. Rejecting both duplicate work and stale watch replacements relies on all local clients sharing the same scorer directory and submission lock.

Private receipts under `.parallax-dev/cloud/approvals/` bind a hashed key to a digest and target ID before work becomes runnable. Keep this directory with the job and watch files across scorer restarts. Receipts persist until the operator removes local history. Do not delete them as part of worker cleanup. An interrupted publication fails closed. A receipt does not provide a transaction across multiple batch files or guarantee recovery after disk loss.

## Boundaries

- A watch polls TBA every two minutes for official scores, three teams per side and a YouTube recording. Backfill includes earlier eligible matches. Without backfill, matches already eligible at approval stay excluded. Newly scored matches and delayed videos can qualify. One automatic slot is the default for new and legacy watches. New automatic submissions wait for other queues to clear. Only jobs from the same watch can fill additional slots. Each allocation occupies a slot through local import, including any deferred preflight retries. Existing rate, timeout and capacity checks still apply. Provider inventory can leave the second slot idle. Lambda and RunPod report regional availability, so a second start requires a fresh capacity check after the first instance has an ID. Eligible waiting jobs are dispatched in creation order, skipping delayed retries.
- Video preparation failures and transient event-feed transport errors, 408, 429 and 5xx responses share a retry budget. They can retry twice before any rental, after two and four minutes, within the same approval and reservation. The worker rechecks the watch before provisioning. A failed paid attempt stops the watch for operator review. Cleanup retries never submit another paid launch.
- The submission lock serializes admission and the final authorization check before each provider create. Both count all reservations, including unfinished work. A failed sibling, cancellation, expired approval, cleanup problem or newly reported overrun can veto a second unpaid start. Already submitted rentals proceed independently. Each worker has a distinct job directory, key and cleanup lock. Transfers may share the uplink. Replay imports remain serialized.
- Each automatic start reserves the entire timer at the approved compute rate, rounded up to a cent. A reported overrun reduces remaining allowance. Short jobs do not authorize extra starts. This limits authorized compute, not the final invoice. Storage, network delays and cleanup time can add charges. Lambda may return no session cost.
- Native Jarvis releases abandoned overdue instances on reconnect. Other cleanup failures retry through the worker after a minute. Recheck the provider if the scorer is offline. A timeout cannot guarantee billing stops during an outage.
- The remote worker waits for final results. For reusable sessions, each downloaded task can import during the rental. The local cloud importer checks the expected match, recording fingerprint, completion, configured final labels, reader failure flags and tracker before publishing the replay. An import failure leaves the downloaded archive available for review.

## Offline evidence and live checks

Run from the configured checkout with the scorer environment and no GPU. The app tests use simulated TBA and provider responses, a temporary SQLite database and synthetic result archives. They run worker logic in process, bypass SSH and model execution, and exercise the actual FastAPI lifespan, routes, replay importer and replay reads. A simulated 31-match approval backfills 24 matches, picks up six delayed videos and a playoff, leaves match 32 pending, and checks the replay count. Other cases cover four providers, restart, cancellation, retry exhaustion, duplicate prevention, queue expiry, budget overruns, provider errors and incomplete final labels.

```sh
HF_HUB_OFFLINE=1 YOLO_OFFLINE=true .venv/bin/python -m pytest -q \
  tests/test_cloud.py tests/test_cloud_app.py tests/test_jarvis*.py \
  tests/test_lambda_cloud.py tests/test_gpu_plan.py
```

For live validation, obtain separate spending approval and refresh the production GPU plan. Check calibration, provider capacity, recording download, remote setup and actual match results on each approved provider. Verify an arriving event video, the published replay and scouting data, final reader and tracker metadata, provider release, key removal and billing. Simulated results cannot establish accuracy, costs or real provider reliability.

### Two-day offline rehearsal

Run the following from the configured scorer environment. The first command exercises the real routes, worker and import code with temporary SQLite state. For the separate Chromium check use a built Studio, Node with Playwright installed and a Chromium browser (set `CHROME` to the executable if needed).

```sh
export HF_HUB_OFFLINE=1 YOLO_OFFLINE=true
.venv/bin/python -m pytest -q tests/test_cloud.py tests/test_cloud_app.py
STUDIO_BROWSER=1 .venv/bin/python -m pytest -q tests/test_studio_cloud.py
```

The full-event test uses rounded elapsed minutes from the archived San Diego 2026 schedule. The 80 qualifications, 13 playoffs and two finals span 1,873 minutes, including a 778-minute overnight break. The fixture contains timing only. Teams, scores, recordings, provider offers, charges and results are synthetic. The simulated server starts 120 minutes in with 11 ready for backfill and one scored match waiting for video. It checks every two minutes. Input includes an identical duplicate, a foreign event, an unscored match, a corrected score and link, and out-of-order videos including the second final before the first. Inventory and feed outages and a higher quote delay dispatch. Two unpaid retries use the same reservation across a scorer lifespan restart.

| Assumed minutes per match | Slots | Watch allowance | Complete when final delayed video detected | Peak pending | Time to drain after detection |
|---|---:|---|---:|---:|---:|
| 8 | 1 | Day 1 Jarvis 58 × $0.44, day 2 Lambda 37 × $0.75 | 94 | 12 | 8 min |
| 28 | 1 | Jarvis 48 h, $41.80 | 62 | 42 | 15 h 2 min |
| 28 | 2 | Jarvis 48 h, $41.80 | 93 | 26 | 28 min |
| 38 | 1 | Jarvis 72 h, $41.80 | 46 | 48 | 30 h 52 min |
| 38 | 2 | Jarvis 72 h, $41.80 | 85 | 34 | 3 h 6 min |

The paired trials assume two devices become available after the early delays. Each approval reserves 95 full 60-minute timers at a synthetic $0.44/hour per device. The maximum combined compute rate rises from $0.44/hour to $0.88/hour. Durations include simulated slot occupancy and assume no additional slowdown from simultaneous transfers. Neither two-slot case stays current throughout the busiest qualification periods.

In each case all 95 unique matches were admitted, submitted, started once, released once and imported. All replays survived reopening the app. No valid match was skipped. The duplicate and correction produced zero extra starts. All five scenarios used the entire authorized start count. These fixed service intervals model the time a queue slot is occupied. They do not measure GPU throughput or predict cost. Separate tests cover failed attempts, stale startup snapshots, orphan cleanup and explicit reapproval.

## Progress during scoring

The remote job record mixes tracking pipeline percentages with fixed startup markers. In particular, the value 55 during reader startup does not measure completion. The worker recognizes the scorer status and message, and exposes a fixed phase label without forwarding remote log text. A percentage is meaningful only for the tracking pipeline, including frame export. During a shared run each match has its own phase. Studio reports transferred replay counts instead of averaging unrelated stages.

A failed or mismatched poll retains the last known phase and flags a delayed update. After 45 seconds without a successful poll Studio also marks that status delayed. After 90 seconds of successful polls with no changed record it shows the elapsed time since the last observed change. These are monitoring hints, not failures. A long reader startup or finalization can have no intermediate estimate. Older workers without phase information show that the stage is unavailable. Transfer, release and local import are separate, and only a successful import makes a replay complete.
