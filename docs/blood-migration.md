# How much of Parallax depends on Python?

> **Historical experiment.** These measurements and commands describe the revisions named here. For the native server, current model boundary and verification, see the [Blood runtime guide](blood-native.md).

28 December 2026 UTC · `codex/parallax-blood` · Code at `c707b48b7` · [Earlier GPU experiment](blood-pipeline.md)

**The current model bindings need a Python host. The number of lines that must stay there is unknown.** At `e12f6525c`, only 444 of the 92,370 Python lines under `web/` imported or directly used symbols from the selected model and inference support libraries. The imports and enclosing functions covered 6,735 lines (7.3%) across 25 files. Removing every other line would break the application.

For example, `web/app.py` accounted for 4,644 lines of that estimate and only 91 direct references. Large functions mix orchestration with inference. Conversely, a caller that receives a detector as an argument can call its methods without importing any model library. A precise count requires extracting the interfaces and exercising each backend.

## What changed in this worktree

| Tracked source under `web/` | Before `e12f6525c` | After `c707b48b7` |
|---|---:|---:|
| Python, including host adapters | 92,370 | 89,811 |
| Blood, including package declarations and tests | 2,214 | 6,011 |
| Lines with direct model or support references | 444 | 444 |
| Imports and functions using those symbols | 6,735 | 6,721 |
| Lines outside all four groups of imports and functions | 53,504 | 51,383 |

The change removes 3,327 Python lines and adds 768, a net reduction of 2,559 (2.8%). **The migration is partial.** There are still ordinary application rules in Python. A line in either language can be a test, comment, blank line, declaration, adapter or implementation. The line totals cannot measure feature coverage.

| Area | Now in Blood | Still in Python |
|---|---|---|
| [Settings](../web/domain/settings.blood) | All 213 registered settings, aliases, source selection, flag parsing and validation | Environment lookup, live override storage, scalar conversion, error reporting and model catalog inputs |
| [Persistence](../web/domain/store.blood) | Core SQLite schema and query templates, allowed render updates and [migration ordering](../web/domain/migrations.blood) | Database handles, transactions, row binding, other stores and async operations |
| [Season](../web/domain/season.blood) and [event rules](../web/domain/events.blood) | Season profiles, override selection, match ordering and calibration epochs | Override files, layout data, network clients and caches |
| [Tracking](../web/blood/tracking.blood) and [clock](../web/blood/clock.blood) | Active time windows, ambiguous identity recovery, bumper match selection, number locking and exclusion zones | Mask generation, image crops, clock acquisition, tracker state and model inference |
| [Label policies](../web/domain/labels.blood) | Vote weighting, confirmation, tie and duplicate removal, runner-up confidence, [lineup sampling and roster elimination](../web/blood/lineup.blood) | Building model requests, processing responses and applying the decisions to replay records |
| [Attribution](../web/domain/attribution.blood) | Visible and missing shooter decisions, retry windows, score increments, batch ball counts, [fire rates, Match13 priors and official-score blending](../web/blood/attribution.blood) | Timeline preparation, Match13 API and final report assembly |
| [Scouting geometry](../web/domain/field.blood) | Legal start projection, obstacle intersection, shortest paths, detours and waypoint times | Loading field geometry and most scouting metrics and exports |

## Interpreting the dependency audit

The [audit](../benchmarks/languages/dependencies.py) reads an exact Git archive and parses tracked Python syntax. It joins aliases at file scope and counts imports and loaded names. For each use it counts the innermost enclosing function and merges overlapping line ranges. Groups overlap. The last row counts the union only once.

| Library family at `e12f6525c` | Files | Direct lines | Imports and functions |
|---|---:|---:|---:|
| Model and inference support, including Torch, SAM, OCR and Supervision | 25 | 444 | 6,735 |
| Image, video and AprilTag libraries | 68 | 948 | 13,335 |
| NumPy and SciPy | 112 | 3,431 | 31,650 |
| Web, database and transfer clients | 11 | 325 | 3,762 |
| Union | 134 | 5,024 | 38,866 |

The audit misses dynamic imports, transitive dependencies, remote services and most methods on passed objects. Aliases reused in other scopes can overcount. It excludes launcher, browser, deployment, training and test code outside `web/`. Reproduce both snapshots from the checkout root.

```bash
python -m benchmarks.languages.dependencies e12f6525c
python -m benchmarks.languages.dependencies c707b48b7 --files
```

## Where the remaining Python lives

| Area at `c707b48b7` | Python lines | Outside all four groups |
|---|---:|---:|
| Field tracking, vision, geometry and identity | 48,862 | 26,575 |
| Server and job orchestration in `app.py` | 19,487 | 9,950 |
| Scouting | 8,980 | 6,250 |
| Student models | 1,123 | 428 |
| FRC judge | 735 | 512 |
| Other readers, adapters, rendering and services | 10,624 | 7,668 |

The largest remaining work is unbundling state and side effects. The scorer still runs under Python. FastAPI, SQLite I/O, video decoding, image transforms, numerical solvers, analysis orchestration and export formatting all retain Python code. For a model-only Python target, move the job lifecycle, replay data and decision state first. Keep tensors, model sessions and image buffers resident with the model runner. Pass bounded observations and batched outputs across the interface. Replacing OpenCV and NumPy calls would also require deciding which native libraries to bind and checking their numerical behavior.

## Verification and timing

Build the [three libraries](blood-pipeline.md#build-and-test) before importing the server. The numeric scorer uses contiguous buffers. The [domain adapter](../web/domain_api.py) passes typed JSON records for structured decisions and retries if the return buffer is too small. The scorer and scouting packages have their own numeric interfaces. Changes to wire formats require rebuilding the matching libraries and restarting the host.

```bash
bash web/blood/build.sh
bash tests/cpu.sh
python -m benchmarks.languages.domain --time
python -m benchmarks.languages.parity
python -S -m scripts.contributor_docs --check
python -S -m benchmarks --check
```

- 30 Blood tests passed. All three libraries passed type checks and lint. The deployment bundle test built all three from the selected Git revision.
- The CPU suite passed 850 tests, with one skip and one standard deselection. The wider integration selection passed 1,346 tests with two skips. These suites overlap. The [previous synthetic fuel-launch failure](blood-pipeline.md#build-and-test) remains outside this passing selection.
- All 213 setting records matched their earlier values. Against Python at `fb85ce493`, all 100 synthetic match reports, 100 live decisions and 100 constrained paths matched. Path coordinates and times use an absolute tolerance of 10⁻⁹. Six scouting reports matched for each of two archived Curie QM8 replays.
- The timing driver generates a 160-second six-robot workload with 10 Hz launch states, 60 Hz air counts, 500 ball events and one score update per second. It warms up both implementations, alternates order and compares the full result on every run. Median CPU wall time across eight calls per version was **164.51 ms for Python and 68.35 ms for the Blood branch** on this host. Sending the whole stream on every increment was substantially slower in development. Batching once per alliance and limiting the launch rows to the relevant time window changed the algorithm as well as the language.
- That timing covers attribution alone. This revision has no new end-to-end GPU timing, cost or accuracy result. The [earlier Vast.ai run](blood-pipeline.md#full-match-result) used `8f182acb5` and still has an unresolved difference in team labels. Retain the original scorer for comparison.
