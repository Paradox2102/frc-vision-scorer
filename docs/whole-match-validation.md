# Validate the whole-match solver offline

Use one finalized capture per match. Compare the delivered replay with the detached paths on exactly the same robot and frame samples. Keep footage, calibration, teams, settings and camera angles fixed. This evaluates robot paths and identities. It does not recompute game scores or change production replays.

## Run from the checkout root

Use the scorer's full native environment and installed model weights. The batch command works offline without a running server or a judge. It writes private data only below `.parallax-dev/hindsight`. Keep the HTML, labels, captures and reports private.

For a first run on an **existing** Curie capture, use the following commands. Change the match key for your own footage.

```bash
umask 077
base=.parallax-dev/hindsight/validation-01
mkdir -p "$base/labels"
cat > "$base/plan.json" <<'JSON'
[
  {"match":"2026cur_qm8","split":"development"}
]
JSON
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.whole_match_batch "$base/plan.json" \
  --out "$base/results" --seed 2102 --blind 24 --targeted 8
```

Add one JSON object per match. Freeze the plan, code, sampling seed and metrics before looking at held-out results. Use `"split":"holdout"` for independent events. The runner rejects repeated match keys and putting the same event in two splits. A split records your study design. It cannot certify what the pretrained models have seen. Keep repeats and changed solver versions in separate result directories.

The runner finds a unique completed dev run with a capture, the cached recording using the same lookup as `parallax dev`, replay metadata by job ID and the corresponding capture. With multiple captures specify `"run":".parallax-dev/runs/my-run"`. To use an archived copy, supply paths relative to the checkout root, for example

```json
[
  {
    "match": "2026cur_qm8",
    "split": "development",
    "run": ".parallax-dev/hindsight/archive/qm8",
    "video": "data/videos/2026cur_qm8.mp4",
    "uploads": "web/uploads",
    "reads": ".parallax-dev/hindsight/archive/qm8/reads.json",
    "extra": true
  }
]
```

- The run directory contains `job.json` and optionally `meta.json` and `bundle/`. Defaults are `web/replays/<job_id>/meta.json` and `.parallax-dev/hindsight/captures/<job_id>/`. Set `bundle` explicitly for a different location. Use the original layout and versioned calibration files in `uploads`. Fixed simulation captures need one matching calibration per camera.
- Omit `reads` to extract standard panel reads from the roster in the capture. Panel extraction defaults to CUDA. Use `"device":"cpu"` for CPU panel inference. S4 chooses its own device. A fresh solve requires local S4 weights even with saved panel packets.
- Set `"extra":true` to include the supplemental corner and 960-pixel coverage searches. Provide `corner_reads` and `coverage_reads` paths to reuse saved packets. With fresh coverage extraction, optionally provide `robot_weights` pointing to the local det_v5 robot checkpoint. The standard and extra solves share the capture, original panel evidence and one S4 extraction. Extra scans cost additional time.
- Existing human and converted simulation labels are found in `data/eval/ground_truth/<match>/<team>.json`. Set `gt_dir` to another **parent** directory. Alternatively, set `sim_dir` to a MantaSim folder with `truth-1080p60.json` and `image-truth-1080p60.json`. The converter runs in memory at stride 3 and 50% visibility. Only use the exact associated render. Frame count, time origin, roster and fps cannot distinguish every possible alternate render.
- Unlabeled matches automatically get review packets. A mismatched existing truth file fails the match. Use the exact recording for those annotations or select `"review_only":true` to explicitly start new sparse checks without using those files.

### If the capture is missing

An ordinary replay lacks the unassigned detections. To create a capture from already cached footage, use a ready scorer configured with the **local** judge and reviewed event calibration. This optional step runs normal inference once and can take a full match's processing time. Skip it for archived captures.

```bash
./parallax dev run 2026cur_qm8 --name validation-cur-qm8 \
  --config-json '{"hindsight_capture":true,"announcer":false,"auto_period_only":false}'
```

Wait through final labels. A missing capture manifest means capture did not finish even if the replay succeeded. Never force a calibration or change a recording to make it pass. Historical extended traces remain supported by the [single-run tool](whole-match-2026-12-20.md#reproduce).

## Review only when needed

Open `results/<match>/blind.html` directly in a browser. There is no server or network dependency. Review blind checks first. Click the requested robot's center at bumper height in any usable calibrated panel. Zoom if necessary. Use the arrows to navigate, **U** for unobservable or uncertain identity, and **Clear** to undo. Export before closing and resume using that JSON file. The page displays original frames without predictions. Put exports in `$base/labels` with their original names, such as `2026cur_qm8-blind.json`.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.whole_match_batch "$base/plan.json" \
  --out "$base/results" --seed 2102 --blind 24 --targeted 8 --labels "$base/labels"
```

The runner saves validated answers per packet. An incomplete packet remains unscored. An import cannot silently drop previous answers. Invalid or off-field clicks must be revised or marked unobservable. Clicks use the recorded camera version at the selected frame and the standard 0.10 m click plane. Calibration and click error affect these checks. Packet IDs bind answers to the video hash, task type, frame, team and alliance. Reuse exports for another solve with the same packet. Changed disagreement selections require fresh diagnostic labels.

- **Blind** draws up to 24 distinct processed source frames uniformly without replacement by default, then one uniform roster team per frame. Empty predictions stay eligible. The draw is independent of model outputs. Results describe the observable subset of this sample. Report unobservable counts alongside results. A small sample or difficult-to-identify teams can bias conclusions about an entire event.
- **Diagnostic** draws up to eight other frames where a named position appears in only some variants or differs by more than 1 m from the first available position. It deliberately oversamples disagreements. Its results are separate and unsuitable for estimating overall accuracy. Set `--targeted 0` to skip. Neither agreement nor disagreement supplies a true label.

## Read results and resume

- `report.json` lists all jobs, errors, review counts, hashes, revision, timings and scores. Failed matches cause a nonzero exit after other matches finish. Unscored jobs have no primary accuracy result. Check both statuses before drawing conclusions. Repeating the command rechecks inputs and solution checksums, reuses completed solutions and retries failures. A changed input, model or code revision requires a new output directory. A stopped solve restarts that match.
- `matches.csv` compares `delivered`, `measured` (visible observations only), `whole` (including estimated positions) and optionally `extra_measured` and `extra`. Standard labels use the existing 0.25 s evaluation grid. Sparse clicks score only at their exact source frames without interpolating truth. The scorer assigns positions one-to-one within 1 m. A single click cannot resolve all close-robot ambiguities.
- Rates are fractions of processed visible samples. `tracked` includes right, wrong and unnamed. `strict` is correct within 0.5 m. `auto` is correct in autonomous. `median_m` covers matched positions. `wrong_s` and continuity metrics are omitted on sparse checks. Columns ending in `_pp` are percentage-point changes from delivered. Any decrease in correct or tracked rate or increase in wrong rate flags a regression for inspection. `<match>/changes.json` lists affected source frames and teams, including gains. These flags do not test statistical significance.
- `events.csv` averages match rates equally within each event, split, truth source and arm. Compare the same match sets. Failed, unobservable-only and pending packets contribute no scores. Keep diagnostic rows out of accuracy claims.
- `wall_final_s` comes from the original job. `prepare_s` includes the chosen evidence preparation, `solve_s` and `extra_solve_s` time the two solves separately. `elapsed_s` measures this batch invocation's work per match, including review export or cache validation. A cached pass retains original solve timings. See `<match>/solution/receipt.json` and `inputs.json` for provenance.
- The runner rejects incomplete grids, shifted truth, timed-out or degraded captures, SAM retries and mismatched inputs. Mirrored panels requiring orientation correction are unsupported in this offline extractor. Investigate skipped matches before comparing events.

Run the focused tests in the [CPU environment](testing.md) with `python -m pytest -q tests/field/test_hindsight_batch.py`. They exercise a generated video, checksummed bundle, saved panel packets, solver, scoring and browser round trip with synthetic appearance vectors.

## Participation before trajectory selection

The offline solver first asks which observations independently support each identity. It masks unsupported team and detection pairs before the path search, gallery matching and contention resolution. Production and the delivered comparator stay unchanged. These experimental gates favor abstention and can substantially reduce coverage.

- **Identity.** A projected, roster-compatible, exact digit read needs detector confidence ≥0.50 and reader probability ≥0.80. The probability is a filter, not calibrated certainty. Each team gets at most one vote per source frame. Reject conflicting numbers on one detection, inconsistent colors, duplicate locations and excessive separation between a read and its detection. Roster corrections, inherited slot names, repeated tracker outputs, appearance and estimates cannot establish participation. A conflicting inherited name can veto an intermediate detection. Only direct observations in supported intervals can seed the appearance gallery.
- **Moving.** Require at least four distinct observations spanning 0.30 s. In one camera epoch, two earlier observations must each be at least 0.80 m from each of two later ones. A lone jumping box cannot establish motion. A moving interval means movement was observed somewhere in it. No claim is made that the robot drove continuously.
- **Stationary.** Require at least four observations spanning at least one second. The bounding diagonals of both the projected bumper positions and corresponding detections must each be ≤0.45 m. Retain direct measurements only. This describes an observed interval. It cannot establish disablement or match-long stillness.
- **Unknown.** Insufficient or ambiguous evidence yields no trajectory for that interval. An unobserved team could be present, absent, occluded or unreadable. Unobservable review answers supply no optimization evidence.
- **Continuity.** Period boundaries, conflicting votes, same-view calibration changes and jumps exceeding 0.45 m plus 5 m/s of elapsed time cut support. Anchor gaps over 1.5 s split a run unless a unique chain of compatible detections connects the anchors in both directions. This exception ends at 4 s and requires every intermediate frame, steps ≤0.20 s and a unique neighbor within 0.25 m plus 5 m/s of elapsed time. Beyond 0.60 s only such chains can supply intermediate detections. For shorter gaps accept a unique compatible detection within 0.45 m of the line between the reads. Ambiguous or contested intermediate nodes cannot be assigned to two teams. Estimates require two measurements in the same supported interval, a reachable displacement, no support break and a gap ≤0.60 s or the configured smaller limit. Never extrapolate beyond the anchors.

Inspect `report.json → jobs[].participation.whole.teams` or the optional `extra` arm for per-team states, reasons, candidate counts, rejected observations and emitted measured/estimated counts. Counts of boxes, distinct frames and output positions have different denominators. The strongest supported interval determines the team summary, with movement taking precedence. In `solution/paths.json`, each robot's zero-based `support` indexes that team's `participation.teams[team].intervals`. Each interval lists first and last source frames, anchor frames, calibrated spatial extent and read indices into the assembled panel packet. `direct` distinguishes accepted anchors from other observations. A measured detection between anchors still has an inferred identity. Intervals can contain holes. Interpret only the positions actually emitted.

New native scans follow the replay's source frames, including nonzero period offsets. The standalone panel scanner also follows the delivered tracker frames. The whole-match runner accepts an older full-video scan only if every tracker frame is on its stride. The audit reports `panel_grid` as `exact` or `legacy_superset`. A stale scan fails before solving. Remove `reads`, `corner_reads` and `coverage_reads` from the batch entry and use a new output directory to regenerate them. For the standalone runner use `--roster` in place of `--reads`. Never shift a neighboring frame into the missing slot. Keep the previous runs and reports in place and pass a fresh `--out` after changing solver code. The receipt hashes the solver sources including the participation module. Blind answers can be reused when packet IDs match. Regenerate diagnostic packets for a changed solver.

### Regression checks

Run the synthetic tests without private inputs. For a local copy of the original Flagstaff QM32 pilot, set `PARALLAX_FLAGSTAFF_PLAN` to a plan with explicit run, uploads and reads paths as above. This enables the saved-capture test. It verifies the original roster, frame count, inherited label count and lone corrected candidate, then projects the saved evidence and solves without appearance or human labels. Run the batch command separately to exercise S4 and compare outputs.

```bash
.venv-ci/bin/python -m pytest -q tests/field/test_hindsight_whole_match.py
PARALLAX_FLAGSTAFF_PLAN="$base/plan.json" .venv-ci/bin/python -m pytest -q \
  tests/field/test_hindsight_whole_match.py -k flagstaff
```

## Weighted recovery experiment

Choose `"participation": "weighted"` in a batch entry or `--participation weighted` in the standalone offline runner. The default `conservative` reproduces the comparator. Use distinct output directories for each mode. The cache key includes the mode, all hindsight modules and original input hashes. A change of solver version requires a new directory. Never compare diagnostic packets as if they were identical random samples.

1. **Confirm participation independently.** Keep the same exact, multi-frame evidence, physical checks and movement classification as the conservative solver. A team with no confirmed movement receives no extra positions. Preserve stationary intervals, all existing outputs and the roster. Appearance uses S4 only against the original direct gallery. Estimated or recovered identities never train that gallery or become new digit reads.
2. **Require local support.** For a confirmed moving team, two independent, reachable exact reads in the same calibrated view and epoch within 1.2 s establish local references. Search both forward and backward, including support from a later read. Link only adjacent detections that select each other as nearest neighbors within 0.20 m plus 5 m/s of travel. Require a 0.30 m advantage over an alternative in both directions. Missing frames, steps over 0.20 s, period changes, incompatible reads and obvious conflicts break the search. Frozen assignments veto collisions without contributing any positive identity vote.
3. **Weight each measurement.** A direct reference scores 1. Other nodes start at 0.93 and lose 0.12 per second from the original read and 0.24 times mean step distance as a fraction of allowed travel. Add 0.36 times the gallery vote and 0.12 for compatible digits. Subtract 0.12 for uncertain color. A matching correction can only help an existing chain. Use the stronger direction and add 0.20 for two distinct supporting references. Stop at four seconds even with perfect appearance. These scores are heuristics, not calibrated probabilities.
4. **Abstain on conflicts.** Require at least 0.55 and a margin of 0.18 against competing local proposals. Competing claims on one node above the preliminary cutoff veto each other. Check proposed positions against nearby same-team observations in both directions over 0.40 s. Reject jumps above the 0.45 m plus 5 m/s bound. Recovery adds observed nodes only, with no new interpolation or extrapolation into missing frames. Real detections may still be assigned the wrong identity.

Version 2 changes only the weighted pair window (previously 0.8 s) and age penalty (previously 0.16/s). Participation confirmation, stationary handling, conflict checks and the four-second ceiling remain unchanged. The report includes `weighted_version`, `pair_window_s`, `age_penalty_per_s`, `local_seed_frames` for moving teams and `recovered` counts. In `solution/paths.json` recovered rows carry `evidence` instead of the conservative interval index. Inspect score, age in seconds, packet read references and original source frames. Recovered slots group consecutive linked observations. A change in slot type can reflect provenance alone. Without independent truth, count physical discontinuities as a diagnostic, not identity switches.

For a paired test compare hashes, team rosters, source-frame grids, detector and S4 weights before counting coverage. Count distinct (team, source frame) pairs. With original set O, conservative C and weighted W, net recovery is (|W| − |C|) / (|O| − |C|). Same-key recovery is |(O ∖ C) ∩ W| / |O ∖ C|. Also compare spatial differences at those same keys. None of these measures establishes accuracy. Run the generated positive, conflict and gap fixtures with `python -m pytest -q tests/field/test_hindsight_weighted.py`.

### Version 2 paired replay

On the three 2026 QM32 captures, weighted version 1 on the original scans produced 14,833 team-frame rows. The original pre-participation optimizer produced 27,631. The paired version 2 replay used the same tracker evidence, videos, rosters, calibration and appearance weights. An exact native scan replaced one old packet that lacked every autonomous tracker frame. The other two old scans already covered the complete grids.

| Event | Weighted v1 | v2 measured | v2 estimated | Total | Added | Dropped |
|---|---:|---:|---:|---:|---:|---:|
| Flagstaff | 4,279 | 4,763 | 28 | 4,791 | 512 | 0 |
| Peoria | 4,107 | 4,265 | 11 | 4,276 | 169 | 0 |
| Rochester | 6,447 | 6,459 | 18 | 6,477 | 30 | 0 |

Verify a combined rollout by solving four arms on the same captures. Compare old and new scoring on old and corrected scans, always by exact team and source frame. Restrict incomplete packets to historical diagnostic controls. In this replay, alignment alone added 387 keys and tuning alone added 318 with no overlap. The joint solve added all 705 plus six more. All 711 additions were measured and 72 fell in processing padding. The unsupported team stayed unknown in all four arms. No existing position moved, no previously occupied detector source changed owner and no new estimate appeared. These checks measure consistency only. Validate identities on independently labeled footage before considering production use.

### Optional recovery with camera segments and adaptive crops

Use the detached runner on a weighted plan with verified native `reads` and no supplemental scans. It uses the same capture and exact tracker clock as the weighted comparison. A new output directory is required.

```bash
.venv/bin/python -m scripts.whole_match_recovery PLAN.json --mode all --device mps --out .parallax-dev/hindsight/recovery-example
```

The device flag selects the local digit reader. CPU and CUDA are also supported. The default mode runs the combined experiment with a baseline. Mode `all` also evaluates the camera override alone, geometry including that override, and adaptive crops without it. Each mode writes the unrestricted candidate to `trial.json`, a conservative overlay to `paths.json`, and an audit of projection corrections. The baseline, alternate crop decisions, module and input hashes, per-stage timing and output checksums stay in the private output directory. Neither run changes production settings.

A plan entry can specify a `panel_epochs` JSON file for a dropped camera. Its keys are `match`, `video` (full SHA-256) and `cameras`. Each named corner contains `segments` with inclusive integer `from_frame` and `until_frame`, `status` set to `adopted` and a `version_id` for a calibrated file in the plan's uploads directory. Keep the existing calibration files there too. Only use independently validated poses on their stable intervals. Omit frames during motion. A gap provides no projected observations. The original capture retains its recorded camera decision.

- Geometry addresses a bumper face displaced from the robot centre. A strong exact read must already attach to a compatible fused robot within 0.67 m. For residuals above 0.45 m, shift along the observing camera's ground ray by the recorded centre offset, capped at 0.35 m. Require improvement of at least 0.10 m, a final residual at most 0.45 m and 0.30 m separation from competitors before and after. Preserve the original node, color and digit conflict checks. Rebuild associations to verify that no source changed hands.
- For a corrected read with detector confidence at least 0.50 and initial roster probability at least 0.80, compare two views of that same bumper box. Try 12% padding with conditional deinterlacing and 25% padding without it. Both greedy strings and roster decisions must exactly equal the original proposed team at probability ≥0.95 in each pass. Keep the smaller probability. One crop still supplies at most one observation. Exact original reads and abstentions stay unchanged.
- The overlay freezes every original row. Require moving participation in both independent solves and exclude stationary intervals from both. Only add measurements, never new estimates. Veto restored-camera-only panel positions, occupied detections, spatial conflicts and unreachable positions within 0.4 seconds. The overlay never votes in either solve. Inspect both outputs to see where the candidate disagrees with previously accepted assignments.

For the three QM32 development captures this process added 429 measurements to 15,544 v2 positions. The camera and geometry arm alone added 253, the crop arm 127. The joint result includes interactions. Twenty gains were in processing padding. Consistency across replays cannot establish correctness. Check identity and location on independent labels before adoption.

### Optional multi-frame digit evidence

Run from the checkout root after the guarded combined recovery has written its receipts. Use a fresh output directory per operation. Set PLAN to the same recovery plan and BASE to its output folder. The reader accepts cpu, mps or cuda.

```bash
D=.parallax-dev/hindsight/digit-test
.venv/bin/python -m scripts.whole_match_tokens "$PLAN" --device mps --out "$D/tokens"
.venv/bin/python -m scripts.whole_match_digits "$PLAN" --baseline "$BASE" --tokens "$D/tokens" --out "$D/results"
```

The first command uses the original standard crops and checkpoint. It retains the probability of each digit and the end token conditional on the crop's own greedy prefix. It never conditions that prefix on roster numbers. The second command verifies the scan hash and reference set, discards changed greedy strings, replays both weighted solves and requires an identical guarded baseline. Optional `--appearance DIR` reuses per-match `MATCH.npz` fused appearance arrays (keys and vectors). The baseline equality check still runs.

For each camera and calibration epoch, pool a maximum of one crop per fused observation per frame, choosing by detection confidence. Require native alliance color, a bumper within 0.45 m and a 0.30 m separation margin. Mutual nearest links must be continuous in the same period. Require at least three frames spanning 0.2–0.8 seconds, at most 0.31 seconds between reads and physically plausible motion. Average token distributions at equal-length positions. Each winning token requires a mean of at least 0.60 and two votes of at least 0.70. Reject confident dissent at 0.90, weak endings and strings differing by more than one digit. Only then check roster membership. These scores are heuristic because adjacent video frames and prefix-conditioned digits are correlated.

Participation must already be moving in both solves. Stationary intervals, other claims, existing assignments, ambiguous support and implausible motion veto new rows. Only voting fused detections can supply a new measured position. No new estimates, propagation or feedback into either solve. Review `paths.json` under each match for `digits` counts, `digit_candidates` before the final guard and `digit_evidence` on admitted rows. Candidate diagnostics never count as trajectory labels. Overlapping windows do not represent independent examples. No production changes.

### Optional projection uncertainty

Add `--projection` to the second digit command and choose a new output directory. This offline stage runs after the digit guard. A camera can support a team on a detector measurement without supplying the coordinate. Inspect `identity_evidence` for repeated native reads and `position_evidence` for the location source, support reference and geometric residuals. These are separate evidence records, not calibrated probabilities.

Project a corner-box midpoint at heights 0–0.20 m. Use the largest change from 0.10 m at ±0.05 m as a sensitivity proxy. At ≥0.20 m sensitivity, test against the resulting depth segment extended by 0.45 m away from the camera for the footprint. Require ≤0.30 m perpendicular or endpoint residual, ≥0.30 m margin over competitors, native alliance color and an existing fused detection with a main box. Require two independent exact frames in one view and epoch along uninterrupted mutual links within ±0.6 s, including one within 0.21 s. Corrected numbers cannot contribute those votes. Stationary intervals, missing participation, competing claims, occupied detections and unreachable transitions veto assignments. There is no feedback into participation.

Replacing an existing panel location additionally requires sensitivity and displacement above 0.45 m. Compare against a straight line between frozen fused measurements within 1.5 s on both sides in the same period. Require at least 0.20 m improvement and at most 0.75 m remaining residual. Only detector coordinates can be emitted. If an unassociated high-sensitivity panel point misses its bracket by over 0.45 m and conflicts with a nearby accepted same-camera replacement within 0.21 s, keep the read in `projection.identity_only` and withhold that coordinate. Roll back other motion conflicts until the accepted set is stable. Review new rows, replacements and exclusions separately. Brackets can be misleading around turns and camera errors may be correlated.

### Three-event experimental reference

### Consolidated offline optimizer

The adopted QM32 reference is `subsequences-v1`. The private manifest at `.parallax-dev/hindsight/experimental-baseline.json` pins 17,116 positions (17,059 measurements and 57 estimates). Four targeted checks covered 73 of the 233 additions over short-gap-v1. Automated assignments for Flagstaff 6479 remain zero. The human observation of a stationary robot behind the HUB does not supply a coordinate or an identity anchor. Production settings stay unchanged.

Run from this checkout with the local pilot, private reviews, archived pixels and models present. The following commands use CPU for offline processing. Plan GPU work before generating new predictions. The holdout plan uses the ordinary batch entry format with explicit run, reads, uploads, device, split holdout and participation weighted. Use the exact tracker grid including period offsets for all camera scans.

```sh
H=.parallax-dev/hindsight
V=$H/validation
export PYTHONPATH=. OMP_NUM_THREADS=1
.venv/bin/python -m scripts.whole_match_optimizer "$V"
.venv/bin/python -m scripts.whole_match_optimizer "$V" --plan "$V/holdout.json"
```

The first invocation replays the three temporal passes on archived barrier outputs and checks each intermediate and final result for exact equality. The second also runs the full recipe from independent captures. Append `--match 2026arli_qm32` for a single plan entry. Repeating the command checks input and stage hashes and resumes finished stages. Use a fresh private output directory after changing code, models, captures, plan entries or calibration. Rebuilds do not require new SAM tracking when the capture is intact. Keep each output directory dedicated to one plan.

The shared driver decodes initial appearance features once. It uses the pinned localized five-digit reader, full-grid native scans and the adopted recovery stages without the pilot's manually selected supplemental scan list. The final temporal passes share one set of anchors, claims and image patches. They build a native graph and a repaired graph, reuse the latter for directional extensions and retain only complete reconciled intervals. Earlier scan modules still compute some diagnostic variants. A stage cannot displace a locked observation after the initial number passes.

The private `subsequences/regression.json` contains review targets and hashes. The compiler verifies 16 targeted packets with 46 positive identity checks, four location choices and one unsure response. The 24 unobservable blind responses supply no identity or location evidence. The 410 distinct scored team-frames include correlated observations from the same clips. Identity checks compare marked boxes at 0.65 IoU. Location checks require the chosen point to be closer and within 12 pixels after projection into the main view. These are regression tolerances, not independent accuracy estimates. The CPU suite replays the private test when available and runs synthetic checks everywhere.

To score a candidate directory containing MATCH/paths.json against the same reviews, run

```sh
.venv/bin/python -m scripts.whole_match_regression "$H/experimental-baseline.json" "$H/new-check" --suite "$H/subsequences/regression.json" --candidate "$H/candidate"
```

A failed review, a lost or changed locked position, or a newly named unknown participant blocks promotion. A changed review archive requires explicit reconciliation before replacing the frozen suite. `pilot/regression.json` contains the gate result. `holdout-report.json` compares the full recipe with its own initial weighted pass. The denominator counts every roster slot at every sampled frame, including occlusions. For holdouts, two different frames no more than 1.2 seconds apart with conflicting exact anchors at confidence 0.95 or higher on the assigned body open one incident per team pair. The command exits nonzero after writing these incidents. Inspect only persistent contradictions that survive technical checks. This screen misses silent mistakes and correlated OCR errors can cause false alarms. Keep review labels out of inference.

The earlier perspective/rejections workflow still targets the 16,540-position predecessor.

The private training-only expansion in `.parallax-dev/hindsight/five-expanded` keeps localized broadcast crops in real.jsonl and derived examples in augmented.jsonl. Its train.jsonl combines both with absolute local paths. Run `PYTHONPATH=. .venv/bin/python .parallax-dev/hindsight/five-expanded/verify.py` to rebuild that index and test the PARSeq loader. Keep all variants with their originals and exclude this pool from model evaluation. The local README documents selection bias, provenance, condition proxies and rebuild commands.

### Targeted bumper recovery

Use the archived projection-v1 baseline. Keep a JSON map from match keys to selected broadcast frame numbers. Only frame numbers are passed to the search, so old team assignments cannot vote. For the QM32 pilot, the private targets.py selects the two active teleop number-reference hotspots in the saved gap audit. From the repository root, use fresh output directories.

```bash
H=.parallax-dev/hindsight
B=$H/target-bumpers
P=$H/geometry-pilot/plan.json
.venv/bin/python -m scripts.whole_match_rescan "$P" "$B/targets.json" --out "$B/new-scans" --device mps
.venv/bin/python -m scripts.whole_match_tiles "$H/projection-pilot/projection-v1.json" --scans "$B/new-scans" --out "$B/new-tiles" --device mps
.venv/bin/python -m scripts.whole_match_bumpers "$H/projection-pilot/projection-v1.json" --targets "$B/targets.json" --scans "$B/new-tiles" --out "$B/new-paths"
```

The first pass searches all panels at 1280 main and 960 corner input sizes with four tracker ticks of context inside each period. An optional tiled pass uses native 384-pixel squares around unassigned main detections at detector size 448. To evaluate the first arm alone, point the last command at new-scans. The private pilot additionally tested two crop paddings before combining with tiles. The standard rescan retains weak detections for diagnostics. Supplemental anchors require detector confidence ≥0.50, exact free digits matching the roster decision and reader score ≥0.95. The 0.10 search threshold is never an identity threshold.

Require two distinct exact frames within 0.6 seconds in one camera epoch on an unbroken mutual-nearest chain. At least one must add evidence over the native pass. Require a selected tick within 0.21 seconds of a supporting read. No extrapolation. Competing assignments, unconfirmed participation, stationary intervals and motion conflicts veto gains. Only original fused detections with main boxes can supply coordinates. Each new row records its source and read references in rescan_evidence. The native packet is indexed first and supplemental reads follow. Unselected matches keep the reference output. This stage never modifies the production scorer or pinned baseline.

### Stationary recovery and partial digits

Use a new private output directory per trial. The reference is a checksummed tight-v1 manifest with a plan, absolute paths to artifacts and a reference directory. The solver uses recorded detections and the original videos. It does not start a production job.

    H=.parallax-dev/hindsight
    .venv/bin/python -m scripts.whole_match_stationary "$H/stationary-pilot/tight-v1.json" \
      --scans "$H/target-bumpers/scans" --tokens "$H/digits-pilot/native" \
      --out "$H/stationary-new"

Omit both switches for native-only stationary recovery. Supply only scans for stationary recovery with high-resolution evidence. Supply tokens and `--partial-only` for the digit arm. Use `--age 0` to require each stationary sample to be bracketed by two reads. Missing supplemental scans mean native-only for that match. Keep the same unmodified scan and token inputs across comparisons.

Stationary recovery requires preconfirmed participation, continuous unambiguous fused detections and two exact main-view reads 0.5–1.2 seconds apart. Each requires detector score ≥0.50 and roster score ≥0.95. The field center must stay within 0.18 m of the first detection with box IoU ≥0.80. Five same-period frames without a detected overlapping robot provide a background estimate. Compare the foreground body and alliance-colored bumper against both fixed reference images. A missing color or appearance test stops recovery. Require per-reference similarity ≥0.65 and mean ≥0.75. Never update a reference from a recovered frame. The four-second age cap measures distance from the nearer endpoint outside the bracket. Use the actual measured center on every frame. Added positions cannot seed the solver.

The optional partial reader consumes saved native PARSeq free-prefix probabilities within continuous same-camera windows. It constructs the unique shortest string up to five digits consistent with observed ordering. It rejects ties, duplicate frames, uncertain endings and unsupported columns. At least two distinct frames must independently support each unambiguously placed digit at ≥0.70 before roster lookup. Partial and stationary evidence never qualify teams for participation. All outputs are diagnostic, with source references and separate counts in each match receipt.

### Complementary views and localized digits

Run the offline overlay from the archived stationary manifest. Use fresh directories for extraction. Omit `--extract mps` to rerun with matching cached OCR. The saved supplemental scans cover selected intervals of two matches. Native main and corner panels cover all three.

```bash
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_faces "$H/stationary-pilot/stationary-v1.json" \
  --scans "$H/target-bumpers/scans" --ocr "$H/new-face-ocr" \
  --extract mps --out "$H/new-face-trial"
```

The reader finds pale strokes near alliance fabric and retries unresolved boxes using deskewed number rows and a wider crop tolerant of color bleed. Localization affects OCR only. A conflicting original identity or conflicting high-confidence exact faces veto the crop. Each new vote requires raw digits equal to the roster choice, score ≥0.95 and detector confidence ≥0.50.

Compare `views.json` (different calibrated cameras), `faces.json` (same epoch and camera with a new read), and `both.json` (either pairing, including cross-camera localized reads). The pair must span two distinct frames within 0.6 seconds on one uninterrupted, unambiguous sequence of fused detections. Only positions between those reads within 0.21 seconds of either qualify. Frozen participation, ownership and movement checks still apply. Inspect `rescan_evidence` on each addition. References index native reads, then supplemental reads, then localized.json. Each localized row points back to the detected box and to the OCR cache row containing the crop geometry. This overlay adds no appearance templates or participation anchors.

### Offline bumper reconstruction

Use the localized-ft-v1 pilot manifest in the hindsight root with its original broadcasts, complementary OCR and association caches, aligned scans and saved captures. Choose a fresh private output directory. Plan local evaluation compute per AGENTS.md. After planning, reproduce the MPS run with

```sh
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_reconstruct "$H/localized-ft-v1.json" "$H/reconstruction-new" --device mps
```

For unclaimed associated detections with a localized digit row, register up to two frames on either side within one camera epoch and processing interval. Require distinct images on both sides, unique forward and reverse matches and at least three agreeing samples over 70% of the patch. Average inlier pixels and retain the center at unsupported pixels. This translation model cannot undo sustained motion blur, reveal hidden digits or correct large perspective changes.

Both arms use frozen PARSeq on the same window selection and real camera margins. Each detector observation contributes at most one vote. Conflicting strong roster reads veto the observation. Use exact reads at 0.95 or better on separate tracker ticks with disjoint support within 0.6 seconds. Existing physical links, participation, geometry, speed and ownership checks still apply. The new pass only adds measurements. Inspect the aligned image pairs in chips, predictions under center and fused, and final/MATCH/{paths,extra}.json within each arm. Compare team and frame keys plus original row contents. Count shared additions separately. These pilots are diagnostic and have sparse labels.


### Longer projective reconstruction trial

This stage takes reconstruction-v1 as its input. The current reference uses the saved reads through the replay command above. To regenerate crops after compute planning, explicitly load the archived predecessor. Keep the current manifest intact.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python - <<'PYTHON'
from scripts import whole_match_perspective as trial
from pathlib import Path
import os
os.umask(0o077)
root=Path(".parallax-dev/hindsight")
cfg=trial.batch.read(root/"reconstruction/reconstruction-v1.json")
assert all(trial.h.file_hash(Path(k))==v for k,v in cfg["artifacts"].items())
out=root/"long-new"
(out/"chips").mkdir(parents=True)
trial.cv2.setNumThreads(1)
entries=trial.batch.read(Path(cfg["plan"]))
for e in entries: trial.extract(cfg,e,root,out/"chips")
trial.short.recognize(out,"mps")
for arm in ("center","fused"):
    for e in entries: trial.replay(e,cfg,root,out,arm)
PYTHON
```

Search ten source frames before and after each unresolved digit crop, excluding neighboring detector ticks. After coarse translation, track texture forward and backward using Lucas–Kanade flow. Fit a homography with RANSAC and reject folds, excessive distortion, poor spatial support or weak correspondence. Rank by alignment, capped sharpness and proximity. Select up to six neighbors with support on both sides and at least one beyond the previous two-frame radius. The homography aligns each observation to the center perspective. It cannot establish a frontal view of a hidden bumper.

Use the same frozen reader for the matched center and fused arms. Strong conflicting roster reads veto the observation. Pair only disjoint source-frame sets, including prior five-frame anchors. Check support.json and the per-crop matrices under chips. Every accepted addition must survive the existing geometry, physical continuity, participation and ownership checks. Retain every pinned row.

### Six-step pairing on perspective-v1

Run from the checkout with saved evidence and an unused destination.

```sh
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_six_step "$H/perspective-v1.json" "$H/six-step-new"
```

The control rechecks exact number pairs through 0.600 seconds. The candidate also admits exactly six consecutive links through 0.620 seconds. Elapsed time uses source frames and the match FPS. Both arms require exact independent reads at 0.95 or higher, disjoint contributing frames, no native number conflict anywhere along the path, and the existing unambiguous links, participation, stationary and ownership checks. No missing detections are interpolated. Each added measurement must be within 0.21 seconds of a read. Inspect each arm's changes.json for source support, timing and confidence. The pass never revises the pinned rows.


### Local bumper recovery on six-step-v1

Run the frozen detector and reader on unclaimed colored main-camera bodies, then compare control, association, detection and combined arms on the same frames. Use fresh private destinations. The second command reuses the first command's scans, border and contrast folders.

```sh
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_local_bumper "$H/six-step-v1.json" "$H/local-new" --device mps
.venv/bin/python -m scripts.whole_match_local_bumper "$H/six-step-v1.json" "$H/local-repeat" --scans "$H/local-new/scans"
```

Each body gets a 288-pixel crop. Within 72 pixels of the bottom edge, retry with shifted context and separately with contrast adjustment for detection only. OCR uses original pixels. Require detector confidence ≥0.50 and exact raw roster text at ≥0.95, with one vote per observation and disjoint frame support. A lower-edge bumper extending beyond the body can attach only to a unique, horizontally overlapping same-color body within 0.80 m of the projection, with no competitor within 1.15 m of either point. Retain the measured body position. The six-step path checks and original participation gate still apply. No existing positions change. Inspect evidence and each arm's changes.json. Cache reuse checks match, predecessor and input key. Regenerate all scans after changing preprocessing.

### Rail recovery on local-bumper-v1

Run from the checkout with an unused output folder. Use the second command for a repeat from both saved detector passes.

```sh
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_rail "$H/local-bumper-v1.json" "$H/rail-new" --device mps
.venv/bin/python -m scripts.whole_match_rail "$H/local-bumper-v1.json" "$H/rail-repeat" --scans "$H/rail-new/scans"
```

Use the final/both paths from local-bumper-v1 as the immutable control. The detector arm runs det_v5 on local rail crops and wider single-frame gaps. The body arm also searches each missing frame for matching upper and middle robot textures from each adjacent observation. The two matches must agree within six pixels on the box edges. Project the detected bottom center using the saved main calibration and apply the standard center correction. Require distinct exact number reads at both endpoints and at the newly localized body, with no competing detection or frozen owner. The reads arm tests new bumper reads with detector body overlap on the original trace. The both arm combines both changes. Check paths.json and changes.json in each arm, including rail_reads and rail_body. The rail/0 source refers to the separate measured box, outside the original fused index. The method is specific to the six-frame pilot grid. Regenerate scans after changing the crop or model settings.

### Body-guided localization on rail-v1

Use fresh output directories under the private hindsight folder. The second command replays the same scan with the original frozen evidence.

```sh
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_guided "$H/rail-v1.json" "$H/guided-new" --device mps
.venv/bin/python -m scripts.whole_match_guided "$H/rail-v1.json" "$H/guided-repeat" --scans "$H/guided-new/scans"
```

Search unclaimed main bodies whose bottom edge is within 100 pixels of the lower boundary in the pilot layout. Search from 51% down the box to 26% below it, clipped to actual camera pixels. Group locally bright strokes near alliance fabric. Require two of three padding choices to give the same exact raw PARSeq roster number at 0.95 or higher. Multiple crops can only provide one vote per body per frame. Reject competing numbers, ambiguous pixel ownership, inconsistent camera geometry and unsafe paths. The original body supplies position. Participation remains frozen. No candidate can displace a prior measurement or estimate.

Compare control (no new pairs), mixed (one guided and one earlier read), overlap (each guided box at least 75% inside a previous local detector box, including weak proposals) and both (full search). All additions require at least one new guided vote and independent support from another frame under the six-step constraints. Inspect guided_reads in changes.json. Rebuild scans after changing region extraction. Preserve the original scan, manifest and source hashes for comparisons.

### Barrier trial on guided-v1

Run with fresh output folders. The second command reuses the saved evidence.

```sh
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_barrier "$H/guided-v1.json" "$H/barrier-new" --device mps
.venv/bin/python -m scripts.whole_match_barrier "$H/guided-v1.json" "$H/barrier-repeat" --scans "$H/barrier-new/scans"
```

Reuse the guided proposals on still unclaimed main bodies. Compare single-frame photometric adjustment and rail trimming (prep), registration of up to two adjacent broadcast frames each way (fusion), processing the reconstructed result (combined), and extending a crop across one detected dark post (side, sidefusion). Single and stacked pool their respective single-image and preprocessed reconstructed approaches. Both lets all alternatives compete for one vote per body, with prior reads preferred. All arms share the same competing-number veto. Control admits no new pairs. Inspect barrier_reads for source frames. Each accepted pair needs disjoint frame support, at least one experimental vote and all original participation, geometry and trajectory checks. No historical diagnostic team or frame list enters the solver.

### Occlusion continuity on barrier-v1

Use the pinned QM32 evidence and original videos on CPU. Use fresh folders for each replay.

```sh
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_continuity "$H/barrier-v1.json" "$H/continuity-new"
.venv/bin/python -m scripts.whole_match_continuity "$H/barrier-v1.json" "$H/continuity-repeat" --patches "$H/continuity-new/patches"
```

This offline trial handles digit occlusion while the robot body remains detected. Use exact single-frame main-view PARSeq reads at 0.95 or higher on both sides. Collapse crop alternatives on each frame. Reject conflicting numbers, competing bodies, breaks in the six-frame pilot grid and participation vetoes. Require adjacent mutual nearest detections, same alliance, clear space, overlapping boxes and textured central appearance consistent with neighbors and both endpoints. Control keeps the old paths. Stable allows up to eight seconds within 45 cm and at least 55% box IoU relative to the first detection. Both also tests short movement up to 1.25 seconds. These are pilot heuristics. Shared background can inflate appearance agreement.

Only interior detections supply new positions. Reconcile against locked paths and roll back an entire proposal if any addition fails. Match JSON records the first veto for each interval with missing interior keys. A veto applies to the whole interval even when only one frame failed. Unbracketed gaps and endpoints are outside this count. Each arm saves paths.json and changes.json with both OCR anchors in continuity_reads.

### Short gaps on continuity-v1

Use the original QM32 broadcasts on CPU and fresh output directories.

```sh
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_short_gap "$H/continuity-v1.json" "$H/gap-new"
.venv/bin/python -m scripts.whole_match_short_gap "$H/continuity-v1.json" "$H/gap-repeat" --images "$H/gap-new/images"
diff -qr "$H/gap-new/both" "$H/gap-repeat/both"
```

Look for one to three missing six-frame samples between isolated main boxes. Match each missing image independently from both original boxes. Require agreement to six pixels, field bounds, plausible displacement and no competing body. Project the best image match with the main calibration and apply the original center correction. Rebuild mutual nearest links, keeping the original exact number anchors and participation vetoes frozen. Intervals require a new matched body before any adjacent observations can gain identity. Never use a recovered position to seed a new interval.

Control retains existing paths. Bands uses two textured horizontal regions. Tiles adds a three-of-four quadrant fallback. Corners adds forward and backward Lucas–Kanade tracking. Both also rechecks short appearance failures across overlapping windows of up to four observations, requiring distributed tracks in both directions, stable geometry and all original conflict checks. Inspect gap_body, gap_frames, continuity_reads and corner_counts in changes.json. Diagnostics include anonymous matches, which may remain unassigned. A static barrier can bias matching, particularly during turns. Use targeted video review before adoption.

### Subsequences on short-gap-v1

Replay the same three captures on CPU using the frozen gap images and continuity patches. Choose new output folders.

```sh
H=.parallax-dev/hindsight
.venv/bin/python -m scripts.whole_match_subsequences "$H/short-gap-v1.json" "$H/sub-new"
.venv/bin/python -m scripts.whole_match_subsequences "$H/short-gap-v1.json" "$H/sub-repeat"
diff -qr "$H/sub-new" "$H/sub-repeat"
```

For a rejected interval between raw reads, test each side independently. To advance from either end, require a second exact number read on that same side within six grid steps. Both must pass the original geometry and participation tests on a stable path. Each additional measured body must link without ambiguity, stay within 35 cm of both anchors, overlap both boxes by at least 65% IoU and match both original appearances. Stop on the first failed sample, including competing reads or lost body support. No new identity can seed another path. A conflict during reconciliation truncates the affected direction. Only existing detections and image-verified short-gap bodies supply positions.

Control uses the pin. Brief allows 1.2 seconds. Stable allows five seconds. Strict raises the five-second raw read threshold from 0.95 to 0.98. Both uses 0.95 and additionally permits normalized correlation from 0.55 to below 0.62 when distributed forward-backward optical flow matches both original anchor patches. Inspect changes.json for direction, continuity_reads, interval, similarity, corner_counts and any gap_body. Diagnostics record the first stopping condition. Directional extensions can share anchors and do not amount to independent accuracy samples. These settings were explored on the pilot broadcasts.
