# Shadow comparison for movement evidence

This local experiment compares Movement v2 and ratings v3 on the same saved frames,
with and without extra observations from the subsequences-v1 offline optimizer.
It writes a new, private report only. It never updates a replay, the database,
a scout's browser edits or the running scorer. No prediction step is involved.

## Reproduce

For a portable check, run the synthetic tests from the repository root in the
[CPU environment](testing.md). No model files or private data are needed.

```sh
python -m pytest -q tests/test_scouting_shadow.py tests/test_scouting_ratings.py
```

The full comparison requires the configured scorer checkout and its private
[optimizer validation workspace](whole-match-validation.md#consolidated-offline-optimizer).
Keep the pin, referenced checkpoints, source recordings, roster JSON next to each
run directory, calibration, original pilot solution receipts, trajectory receipts
and holdout inputs in their original locations. A fresh clone does not contain these.
Use a fresh output filename. Omit the three optional hand checks when local
annotated replays are unavailable.

```sh
HF_HUB_OFFLINE=1 YOLO_OFFLINE=true .venv/bin/python -m scripts.scouting_shadow \
  .parallax-dev/hindsight/scouting-shadow.json \
  --validation .parallax-dev/hindsight/validation \
  --hand-check 2026cur_qm8 --hand-check 2026casnd_qm14 --hand-check 2026hop_qm45
```

The script checks capture/video identity, chunks, frame grid, roster, clocks,
source versions and stage inventories. The pilot must match pinned paths and its
original capture receipts. Holdouts must match all twelve chained optimizer
receipts, including code and model hashes. A mismatch invalidates the run.
Rebuild stale inputs with the optimizer rather than editing receipts.
These checks establish local reproducibility. They cannot establish a correct ID.

## Decision rules

* Preserve every existing measured position. Only add a visible fused body on
  the field with an eligible participant and two distinct high-confidence exact
  number anchors bracketing the frame on that body, at most 1.2 seconds apart.
  Require the saved anchor probability to be at least 0.95. Repeated model
  observations are correlated. No confidence flag is written back.
* Split at period or slot changes, missing samples, displacements above
  6 m/s plus 0.15 m per step, competing claims, another robot within 0.85 m
  or disagreement over 0.6 m with an existing measurement. These are conservative
  screening assumptions. A switch that passes these checks is still possible.
* Assign shadow runs separate slot IDs. Speed windows stop at every handoff,
  including handoffs back to existing measurements. Ignore estimated positions.
  The script reports added in-clock frames separately from usable speed seconds.
* Both arms use the same scoring functions and omit scoring, defense and
  announcer sidecars. Performance is a movement-only diagnostic. Count a new
  inactivity decision as an exception, never as evidence of a disabled robot.
  A phase crossing the 50% threshold can still have unclear performance.
* The optional hand check uses the latest completed replay of each supplied
  match. It pairs visible human clicks to the nearest recorded frame within
  half a sample, once per team per frame, using the normal fingerprint or
  autonomous-start alignment. It measures the fraction of available positions
  within 1 m of the labelled team. This tests the original replay categories
  only. Labels never enter either arm of the shadow comparison.

## Results on six saved qualification 32 matches

| Event | Added in-clock observations | Usable speed before (robot-s) | After (robot-s) | Change |
|---|---:|---:|---:|---:|
| Flagstaff | 409 | 352.50 | 370.70 | +18.20 |
| Peoria | 700 | 231.50 | 262.25 | +30.75 |
| Rochester | 665 | 368.47 | 394.29 | +25.82 |
| Arkansas | 432 | 207.20 | 225.50 | +18.30 |
| Florida | 327 | 579.16 | 600.86 | +21.70 |
| North Dakota | 85 | 46.84 | 49.22 | +2.38 |
| Total | 2,618 | 1,785.67 | 1,902.82 | +117.15 |

The last three events were holdouts and gained 42.38 robot-seconds. Team
appearances meeting the 30-second threshold rose from 22 to 24 of 36. Only
two additional main phases reached provisional performance grades, both
neutral with review needed. Six inactivity decisions persisted, none were
added. No phase lost observed time. Flagstaff 6479 remained unassessed.
The six captures had populated state and boolean confirmation on all 36,630
named rows. They contain substantial unknown and tentative time.

All 17 human tracks from three separate matches required autonomous-start
alignment. The within-1-m counts were 13,141/13,446 for measured observations,
11,332/11,536 for their speed-bearing subset, 3,638/4,021 for tentative IDs and
866/1,455 for coasting. Samples are correlated and alignment, projection and
identity errors can all affect these numbers. Those matches have no paired
optimizer captures here, so these counts cannot verify recovered identities
or rule out false inactivity. Keep production on the original measured-only
rule pending independent paired validation of additions and changed grades.

## Independent human validation

The two modes below keep approximate replay checks separate from matched
optimizer evaluation. Neither command starts tracking or changes a replay.

For diagnostics, pass `--hand-check MATCH@REPLAY_ID` for each completed local
replay. An unambiguous ID prefix works. Omitting the ID selects the latest
completed replay. The report stores the resolved ID and metadata hash. Read
`hand_checks[].alignment` before comparing runs. Different video fingerprints
may use the existing scorer's autonomous-start alignment in this mode only.

For strict evaluation use a **separate holdout plan** containing only matches
with independently annotated original videos. Use a distinct event for each
entry. The configured checkout must have already completed the
[offline optimizer](whole-match-validation.md#consolidated-offline-optimizer)
for this plan. Each explicit run directory needs an adjacent
`<match>-roster.json` containing the two alliance lists. Use the same pinned
pilot, source files, model hashes, captures, video and calibration that
produced the receipts. From the checkout root run

```sh
V=.parallax-dev/hindsight/validation-labelled
HF_HUB_OFFLINE=1 YOLO_OFFLINE=true .venv/bin/python -m scripts.scouting_shadow \
  "$V/paired.json" --validation "$V" --matched-gt data/eval/ground_truth
```

The option requires existing human tracks for **every holdout**. It rejects
missing or mixed labels, simulation sources, mismatched teams, different
fingerprints, dimensions, fps, frame counts, autonomous starts, incomplete
jobs and stale receipts. The pilot remains an unlabelled regression control.
Run labels through scoring only after locking the solver and producing its
paths. Never change fingerprints or trim labels to get a match.

* `strict_truth.arms` compares the final delivered replay, confirmed visible
  observations, their usable-speed subset, the complete optimizer, the
  guarded shadow and its usable-speed subset. The original replay and complete
  optimizer include their respective non-measured positions. Only the two
  measured arms and their speed subsets correspond to scouting.
* The standard scorer assigns positions one-to-one within 1 m before checking
  IDs. It samples visible human references at 0.25 s with the existing 1 s
  interpolation limit. Each arm must have identical processed team/frame keys.
  Coverage includes unnamed and wrong matches. Divide `wrong` by `samples`
  for the wrong-team share of all processed visible reference samples. Divide
  by `right + wrong` for the conditional rate among named matches. Pairwise
  outcome tables and `new_wrong` locate changes for review.
* Per-team `first_named` and `last_named` contain the replay source frame and
  predicted team at the first and last named spatial match in the **final**
  output. These endpoints can be wrong. They are not live snapshots. The job
  records WebSocket completion and final-label wall time separately. Time to
  first live label is unavailable and stays null.
* Check `before`, `after`, `new_inactivity` and `human_visible_phases` together.
  Human x/y spans describe the available visible clicks, including outliers.
  Neither small spans nor absent observations establish inactivity. A team
  without human tracks cannot be verified. In particular, the five-team Curie
  set cannot establish the sixth robot's accuracy.

### Prepare a private cloud export

The standard replay alone lacks the unassigned detections and associations.
When a developer explicitly requests `hindsight_capture=true` for a worker job,
the shared Jarvis pull helper also requests a private `capture.tar` before
release. Studio does not turn this on by default. This sidecar is separate
from the normal replay and database archive. An optional capture failure
leaves the standard replay intact. Never use a partial file.

The exporter includes the worker's exact adopted camera versions, including
segment versions, layout, final replay metadata, job and committed capture
chunks. It checks serialized camera hashes against captured updates and
limits the file payload to 2 GiB. The importer rejects unsafe archive members,
changed files, missing epochs and mismatched local video. It verifies capture
and roster identities before publishing a fresh private folder. No calibration
is installed into the live scorer. Moving main-camera segments are preserved
for inspection but the current optimizer requires a stable main camera.

```sh
# Replace JOB and the video path with the completed run and exact source.
X=.parallax-dev/hindsight/private-export
.venv/bin/python -m scripts.scouting_capture \
  .parallax-dev/jarvis/JOB/capture.tar "$X" --video /path/to/source.mp4
```

This workflow needs a finalized evaluation capture and local checkpoints.
It does not submit jobs. The cloud export must include an entry JSON with
`match`, `run`, `video`, `bundle` and `uploads` (optional `device`), using explicit
local paths. Keep `job.json` and `meta.json` in the run, and
`<match>-roster.json` (red and blue lists) next to the run directory.
Preserve the entire manifest and chunk set, original video and calibration.
Select a new event outside the pilot. Never copy credentials into an export.

The raw capture does not include the optimizer's native panel scan. Prepare
one fresh folder per export. This step validates the capture, checks the
roster and delivered grid, then runs the installed bumper models locally on
CPU at exactly those frames. It does not rerun SAM. The optimizer also uses
local models. Its appearance extractor auto-selects Apple Metal even with a
CPU plan, so the example disables MPS detection for this process only.

```sh
export HF_HUB_OFFLINE=1 YOLO_OFFLINE=true CUDA_VISIBLE_DEVICES=-1
V=.parallax-dev/hindsight/validation-export
.venv/bin/python -m scripts.scouting_capture "$X/entry.json" "$V"
.venv/bin/python -c 'import web.device; web.device.best_device=lambda:"cpu"; from scripts.whole_match_optimizer import main; main()' "$V" --plan "$V/holdout.json"
```

Run strict evaluation as above first. When historical human labels share a
single different fingerprint, a separate diagnostic can test the standard
scorer's autonomous-start alignment. It requires exact fps, frame count,
dimensions, team identity, alliance and a zero-offset, unit-scale match
clock. It will refuse an identical source, shifted clock or mixed recordings.

```sh
.venv/bin/python -m scripts.scouting_shadow "$V/clock.json" \
  --validation "$V" --clock-diagnostic data/eval/ground_truth
```

The result lives only under `clock_diagnostic`. The `strict_truth` field stays
null. Clock agreement cannot exclude edits, different frames or clock drift.
Use discrepancies to investigate, never to certify accuracy or change defaults.
Recover the exact annotated file or label the actual source independently for
strict validation. A new accuracy-first GPU run requires the production-mode
evaluation planner and separate authorization.
