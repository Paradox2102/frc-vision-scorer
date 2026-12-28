# Native developer and evaluation commands

Run these commands from the checkout root. The launcher dispatches them to the
Blood `bench` package. Label files, source videos, replay databases, cropped
images and private run records stay on the scorer host. Use a separate output
directory for each run.

## Process a reference match

```sh
./parallax dev list
./parallax dev prepare 2026cur_qm8 --video /path/to/match.mp4
./parallax dev run 2026cur_qm8 --name baseline --dry-run
```

Preparation checks the first video frame and refuses to replace an existing
recording. Omitting `--video` looks for a local recording and, if missing,
requests the match video through TBA and yt-dlp. Before a real run, start
the local scorer and confirm the event calibration and selected reader.
A configured hosted reader can incur charges.

```sh
./parallax dev run 2026cur_qm8 --name baseline
./parallax dev evaluate --latest --json
./parallax dev run 2026cur_qm8 --name candidate --config-json '{"sam3_track_fps":8}'
./parallax dev compare baseline candidate --json
```

The driver uses the scorer's configured localhost port or `--port PORT`.
It records the video fingerprint, revision, effective settings, job timings
and final label state under `.parallax-dev/runs/NAME`. Developer runs
disable automatic Drive uploads. Evaluation also accepts `--name NAME` or
`--replay ID`. Comparison checks that the match and source video agree.

## Score hand labels

```sh
./parallax evaluate --help
./parallax evaluate matches data/eval/ground_truth
./parallax evaluate labels data/eval/ground_truth 2026cur_qm8
./parallax evaluate fingerprint /path/to/match.mp4
./parallax evaluate score --match-key 2026cur_qm8 --all-replays 3
./parallax evaluate score --replay ID --period auto --details --json /path/to/metrics.json
```

The scorer accepts a unique replay prefix or the latest completed replay
for a match. With `--all-replays N` it returns the newest N completed rows.
One result is a JSON object. Multiple results form an array, retaining a
per-replay error if a recording or label cannot be aligned. The database
defaults to `PARALLAX_DB_PATH` or `frc_scorer.db`. Override it with `--db FILE`.

Labels default to `data/eval/ground_truth/MATCH/TEAM.json`. Supply
`--gt-dir DIR` to choose another tree or `--gt-docs FILE` for an array
of hand-label documents. Use `--meta FILE` to evaluate an offline relabel
against the same source video. The evaluator reads the replay without
updating its files or database row.

| Option | Meaning |
|---|---|
| `--period full` or `--period auto` | Score the full match or autonomous period. |
| `--match-radius 1.0` | Maximum separation in metres for a predicted position and a label. |
| `--eval-step 0.25` | Alignment grid in seconds. Zero includes every keyframe. |
| `--lag-ms 0` | Correct follow-mode labels for reaction lag at the recorded playback rate. |
| `--score-shift 0` | Move the scored position away from the main camera by this many metres. |
| `--force` | Assume identity alignment on mismatched recordings. Inspect the resulting warnings. |
| `--details` | Include individual sample records. |

The evaluator aligns labels to source frames, interpolates tracks for
one-to-one position assignment and distinguishes estimated, visible and
unknown observations. Inspect coverage, position error and lost or
misidentified seconds together.

### Evaluate a pulled result

```sh
./parallax evaluate pulled --replay-json /path/to/row.json \
  --meta /path/to/meta.json --video /path/to/match.mp4 \
  --root /path/to/local/checkout --match 8
```

The row needs `id` and `match_key`. Supply the original local checkout with
`--root` to use its labels, database roster, camera calibration and Manta
cache. The default target centre adjustment for this command is 0.475 m.
Only the remainder beyond `summary.output_center_push.m` is applied.
Manta comparisons read `data/manta_cache/EVENT_qual_N.json` locally.
Set `--match` to the qualification number, which defaults to 8, and
`--event` if it differs from the match key. Use `--no-manta` to skip.
For full hand-label details on a pulled replay, use `evaluate score`
with the same `--replay-json`, `--meta`, `--video` and `--root` options.

## Audit identities

```sh
./parallax evaluate audit-sample --replay ID --n 150 --seed 0 --out .parallax-dev/audit-run
./parallax evaluate audit-score --audit .parallax-dev/audit-run \
  --answers /path/to/answers.jsonl --min-conf 0.7 --report
```

Sampling draws from labelled and unlabelled slot time, reserves an
autonomous share and writes `audit.json`, `samples.jsonl`, `items.jsonl` and
JPEG crops. Adjust the shares with `--unlabelled-frac` and `--auto-min-share`.
The sampling command also accepts pulled replay inputs. Keep the pipeline
labels in `samples.jsonl` separate from the reviewer inputs in `items.jsonl`.

Each answer line contains `sample_id`, `team` and `confidence`. Scoring
weights answers by the sampled strata and estimates uncertainty by bootstrap.
Use `--json FILE` for estimates, `--dump FILE` for individual decisions and
`--no-gt` to skip the comparison with hand labels.

**Optional model review sends images to the configured reader. Hosted Jev
calls may cost money.** Check the destination before running this command.
The limit counts sampled items. Omitting it or passing zero uses every item.
Mode `multi` submits all available views of a sample together. Mode `views`
asks once per view and marks conflicting high-confidence teams as unsure.

```sh
./parallax evaluate audit-jev --audit .parallax-dev/audit-run --mode multi --limit 10
```

## Drive a single timed job

Run `./parallax pod-job` on a host with an already running scorer and
access to its replay database and files. This command submits a real job.
It does not rent hardware. Review job settings, profiling and reader
charges before submitting.

```sh
./parallax pod-job --video /path/to/match.mp4 --match-key 2026cur_qm8 \
  --event 2026cur --loaded-event --host 127.0.0.1:8004 --app-dir . \
  --config-json '{"sam3_track_fps":8}' --label R2 --out .parallax-dev/jobs/R2.json
```

The driver checks for an active job unless `--allow-busy` is present.
`--loaded-event` requires the event to be active and preserves reviewed
calibration. Omitting it loads the event. Keep credentials out of
`--config-json` and job files.

Poll the output JSON for progress. `wall_job_s` measures submission to
WebSocket completion. `wall_final_s` includes waiting for the replay row
and final labels. A dropped progress connection still allows the replay
to finish. In this case `ws_status` can be `closed` and `wall_job_s` null.
An explicit server error stops the wait. The finalization timeout defaults
to 900 seconds and accepts `--final-timeout SECONDS`.

Local profiling records available GPU samples and can attach py-spy to
a newly started Python model worker of the verified local scorer. Use
`--pyspy-rate HZ` to change the default 20 Hz rate or `--no-profile` to
skip profiler sidecars. Peak memory sampling still runs when available.
The terminal record includes any profiler errors. A missing profiler
does not invalidate the replay.

## Hardware comparisons

```sh
./parallax benchmark --json
./parallax benchmark --presets --export /path/to/new-report.json --provider local
./parallax benchmarks --check
```

The first two commands require a compatible accelerator and model installation.
The component benchmark measures detector inference, loading 16 synthetic
JPEGs, and drawing HUDs. The loader verifies that threaded and serial output
agree. The preset benchmark warms SAM 3 on eight frames, then measures
three cycles of 20-second clips at 5, 10 and 15 fps. Each clip tracks three
targets on one camera. Native detector timings include communication with
the model worker. Deterministic synthetic image generation differs from
the older NumPy generator, so retain the software version with timings.

Use `--apply` to save suggested settings or `--clear` to forget saved tuning.
With `--runtime docker`, measurements execute inside the container and the
launcher writes any export on the host. Export requires a new filename.
The plural command `./parallax benchmarks` regenerates the reviewed table
from JSON reports and concurrency trials. Its `--check` mode verifies the
existing file offline. See the [benchmark protocol](../../benchmarks/README.md).

## Integration and tests

The optional Python analytics tools in `scripts/score_ground_truth.py`,
`scripts/audit_replay.py` and `deploy/runpod` use the native evaluator.
Their importable helpers support existing offline notebooks and sweep
tools. The scorer and native commands run independently of those scripts.
Only model operations require Python workers.

```sh
(cd web && blood test bench)
bash web/host/build.sh --if-needed
python -m pytest -q tests/test_native_dev.py tests/test_native_pod_job.py
```

The integration tests use loopback servers, temporary databases and fake
model, Docker, GPU and reader commands. They need no rental or hosted reader.
