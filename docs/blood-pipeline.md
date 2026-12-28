# Blood in the Parallax scoring pipeline

> **Historical experiment.** These measurements and commands describe the revisions named here. For the native server, current model boundary and verification, see the [Blood runtime guide](blood-native.md).

28 December 2026 · Branch `codex/parallax-blood` · [Aggregate measurements](../benchmarks/languages/curie-qm8.json) · [Original language study](language-study-2026-12-28.md)

**Keep this branch experimental.** The integrated scorer completed an entire match. It saved 11.4 seconds in one 14-minute run. That difference is small enough for run order, GPU workload or model responses to account for it. The replay had the same score at every frame and different robot labels on 185 frames.

The [later migration](blood-migration.md) adds the domain library and moves more scoring, identity and field rules to Blood. The cloud timings below apply only to the revisions named here.

## What ran in Blood at the first comparison

The server requires the [Blood scorer](../web/blood). It has no Python replacement for the ported rules. The [Python adapter](../web/native.py) calls the shared library in process. The final replay records its SHA-256, per-function call counts and rejected calls in `summary.engine`. The measured run recorded 76,706 calls across 42 functions, with zero rejections. Counts cover calls in the recorded job context. They do not measure CPU time or the percentage of the application that moved.

| Area | Blood responsibilities | Remaining Python responsibilities |
|---|---|---|
| Jobs and clock | Queue decisions, pause, stop, retention, reader preflight, clock ranges, start indicator, frame and camera schedules, order of final passes | FastAPI, WebSockets, job objects, concurrency, I/O, configuration and the loop that executes the plan |
| Tracking | Multi-view clustering, Kalman updates, association costs and assignment, motion gates, smoothing, final position projection | Video and calibration, model inputs and outputs, image processing, track objects and histories |
| Identity | Reader timing, backoff, evidence weights, slot and segment rules, window construction, digit decisions, uniqueness, propagation and bracketed fills | Model clients and batching, crops, lineup prompts and responses, remaining registry and elimination rules |
| Scoring | Ball linking, goal decisions, shot origins, score resynchronization, shooter choice, volley extraction, ball counts and credit weights | Detectors, OCR, pixel processing, remaining attribution and game-specific rules, replay serialization |
| Offline paths | Dynamic programming and conflict resolution | Building the observation graph, evidence preparation, report generation. This optional solver was tested separately. |
| Scouting | Held samples, motion segments and speeds, cycles, autonomous path alignment, inbound crossing attempts, hidden gaps and defense classification | Loading, aggregating, ranking, export and the remaining metrics |

The [scouting package](../web/scouting/blood) runs separately when reports are requested. It was tested locally from both cloud replays. It was added after the cloud scorer was built.

**At `e12f6525c`, this was a partial application rewrite.** The two packages contained 2,214 lines of Blood including their package declarations and tests. The branch removed 1,776 lines of Python under `web/` and added 857, including the adapters. At that revision 92,370 lines of Python remained there. The server, database, calibration tools, media stack, remaining algorithms and export layer could be ported independently. Keeping the Python integrations for SAM 3, YOLO, PARSeq, Gemma and Whisper preserves the working model stack. The browser client remains JavaScript.

## Full-match result

The baseline was committed main `fb85ce493`. The candidate was `8f182acb5`. Local edits on main were excluded. One Vast.ai RTX 5090 with 32 GB VRAM ran the original first and the Blood scorer second. The machine had 12 effective EPYC 9115 cores, 64 GB RAM and 120 GB disk. Each arm started a fresh scorer and judge with a separate database and replay directory. The two runs shared the Python environment, model files and host caches. Cache warmth and ordering remain possible confounders.

Both processed Curie qualification 8 (`2026cur_qm8`) from a 60 fps recording at 10 Hz, with both autonomous and teleop enabled. The comparison checked the video and calibration checksums, settings, per-job overrides, event roster, periods, processing ranges and sampled frame numbers. Both arms used SAM 3 on the main and two corner cameras, local S1/PARSeq digit reads, local Gemma for visual judgments and local announcer processing. Both reached final replay completion with zero recorded reader errors, no degradation warnings, 383 label windows and 485 transcribed words.

| Elapsed time or output | Original | Blood branch |
|---|---:|---:|
| Job through final replay | 835.7 s | 824.3 s |
| Clock scan | 17.89 s | 17.08 s |
| Corner calibration | 20.23 s | 29.99 s |
| Frame export | 23.58 s | 29.44 s |
| SAM 3 tracking | 396.35 s | 410.23 s |
| Analysis loop | 254.40 s | 217.84 s |
| Window labels | 71.13 s | 69.11 s |
| Announcer | 24.32 s | 24.42 s |
| Peak GPU memory | 19,469 MiB | 19,449 MiB |
| Final score, red / blue | 434 / 248 | 434 / 248 |
| Fuel volleys | 66 | 68 |
| Airborne hub balls, red / blue | 559 / 350 | 559 / 350 |

The 36.56 s reduction in the analysis loop is worth investigating. Tracking alone took 13.88 s longer in the second run. Stage timers are diagnostic and do not sum to the job wall time. Setup, weight downloads and server startup are outside the measured job. The provider billed **$0.63** for setup and both runs ($0.616 for the GPU and $0.014 for disk). Bandwidth and hosted model charges were zero. The instance was destroyed and its absence verified.

## Where the replays differ

The same hand labels covered five robots, with 3,085 of 3,096 visible samples inside the processing ranges. Scoring used the original source fingerprint and the event roster. One team was missing from the original replay's inferred slot list, which makes that list unsuitable as ground truth.

| Visible sample metric | Original | Blood branch |
|---|---:|---:|
| Mean coverage across robots | 84.69% | 84.69% |
| Correct team | 67.97% | 69.63% |
| Wrong team | 1.75% | 1.78% |
| Tracked but unnamed | 14.75% | 13.06% |
| Median / p90 position error | 0.332 / 0.658 m | 0.332 / 0.658 m |
| Misidentified robot time | 13.50 s | 13.75 s |
| Lost robot time | 119.75 s | 119.75 s |
| Slot switches | 125 | 125 |

- All 1,707 frames agreed on scores and tracking states. Of 8,203 paired positions, the largest difference was 7.2 × 10⁻¹⁵ m. Exact float comparisons flag 804 frames.
- The saved digit inputs matched exactly. The original and Blood code returned identical team and confidence decisions for all 383 windows, including 177 named by digits. The separate lineup stage accepted 48 windows in the first run and 57 in the second. Label fields differed on 185 frames. Fuel volley counts and small fractional amounts of team credit also changed.
- The run did not retain raw lineup replies. We cannot separate the effect of model responses, crops, scheduling and the port from these results. A separate test on the saved positions gave both implementations identical synthetic evidence. Window formation, conflicting labels and propagation agreed. It cannot reconstruct the missing live replies.
- For each saved replay separately, both versions produced identical reports for autonomous paths, cycles, movement, defense types, shift heatmaps and archetypes. Reports can still differ between the two replays because their inputs differ.

Before merging, capture the lineup cards and replies privately, feed identical responses to both implementations, then repeat full jobs in reverse order and on a second event. An increase in correct labels accompanied by more wrong labels deserves review on a larger sample.

## Build and test

The tested target is Linux x86-64. Install the [Blood 0.0.25 release](https://github.com/anomalyco/blood/releases/tag/v0.0.25) and Clang 18. Put the extracted compiler on PATH with its bundled files. The [CI recipe](../.github/workflows/ci.yml) pins the archive digest. Use the [Python test environment](testing.md) for CPU tests.

```bash
export BLOOD_CC=clang-18
bash web/blood/build.sh
bash tests/cpu.sh
python -m benchmarks.languages.parity
```

The build runs Blood tests, type checks and lint before installing the scorer, domain and scouting libraries and their headers in the ignored `.parallax-dev/blood/` directory. The launcher builds missing or outdated libraries on startup. Rebuild explicitly after changing compilers or switching branches. Restart the scorer after rebuilding. The Linux GPU bundler compiles libraries from the chosen Git revision. Keep the build and runtime architectures and C libraries compatible. Other platforms and release installers have not been validated.

At the first comparison the CPU suite passed 845 tests with one skipped replay smoke test and one standard deselection. All 16 Blood tests passed. The broader scouting suite passed 269 tests with two local-data skips. A separate focused suite passed 398 tests and failed `tests/test_fuel_launch.py::test_detector_classifies_shooting_vs_passing_and_extracts_volleys`. Its synthetic shooter was classified as idle in both the unchanged baseline and the new branch. The failure remains open. Counts overlap between suites.

The [comparison drivers](../benchmarks/languages/README.md) require the baseline Git object. The policy agreed on 93,312 cases. All 44 synthetic path graphs, 40 full optimization problems, 100 volley sequences and four archived path solves agreed. In 100 smoothing sequences the position and velocity differences were within 10⁻⁹.

## Compare two runs

Use a separate working directory, database, scorer and output directory for each revision. Stage the same private event fixture, calibration files, source video, profile and weights in both. Set `AUTO_CALIB_ON_LOAD=0` to keep the staged calibrations. Start the matching local judge and server, then run this from each checkout with its Python environment active. Set `OUT` to an absolute private directory and use the same video path and calibration filenames on both arms.

```bash
set -eu
mkdir -p "$OUT"
sha256sum "$VIDEO" web/uploads/*2026cur*.json > "$OUT/fingerprints"
curl -fsS http://127.0.0.1:8004/api/settings | python -c '
import json, sys
knobs = json.load(sys.stdin)["knobs"]
json.dump({k["name"]: k["effective"] for k in knobs}, sys.stdout, sort_keys=True)
' > "$OUT/settings.json"
python deploy/runpod/pod_job.py --video "$VIDEO" --event 2026cur \
  --match-key 2026cur_qm8 --no-profile --label "$ARM" --out "$OUT/job.json" \
  --config-json '{"auto_period_only":false,"sam3_track_fps":10.0,"tracking_backend":"sam3","window_labels":true,"announcer":true}'
job=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["job_id"])' "$OUT/job.json")
cp "web/replays/$job/meta.json" "$OUT/meta.json"
```

Stop both server processes between arms. Use the Blood checkout with the full scorer environment, the matching ground truth and the same local event JSON. The first command checks both jobs and scores them. The second runs the six scouting comparisons in isolation.

```bash
python -m benchmarks.languages.pipeline "$ORIGINAL" "$BLOOD" "$VIDEO" "$EVENT_JSON"
python -m benchmarks.languages.scouting "$EVENT_JSON" "$ORIGINAL" "$BLOOD"
```

Keep source footage, job folders, settings, raw labels, logs, keys and model files private. Only aggregate measurements are included here.

## What this means for AI-assisted changes

An agent editing a Blood decision can inspect its callers and run a focused test without loading a model. The compiler catches undeclared services inside that code. It cannot check the order of numbers that Python puts into a foreign call, a wrong threshold or a changed team assignment. A large part of the application still runs outside those checks.

For each new port, define the inputs, units, sentinel values and output shape beside the export. Test malformed lengths and boundary values. Run both implementations on the same recorded inputs. Prefer one call per sequence to per-detection calls. The existing positional arrays are the biggest maintenance risk for an AI editor. Generated typed bindings would reduce that risk. This trial measured execution and replay quality. It did not measure how often an AI agent makes a mistake or how long a review takes.
