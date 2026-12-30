# Robot tracking and heading across seasons

30 December 2026 · [Code](../scripts/robot_motion/) · [Per-match results](../benchmarks/robot_motion/) · [Matched baseline](../scripts/lineup/matched.py)

**New whole-match jobs use S4, motion-only gap filling and protected position refinement.** The [full-match comparison](robot-model-full-runs-2026-12-30.md) led to the new default. The original coordinates still govern scoring and shooter attribution. The gap-filling results below describe the earlier pipeline.

## Default integration check

We replayed each frozen B1 solver result through the production whole-match writer twice with the new setting and twice with it disabled. We held upstream detections, reader evidence and the entire solve fixed. Both repetitions matched exactly at the frame level. Every existing entry was unchanged, including older estimates. All added rows had state `estimated` and source `motion_estimate`.

| Match | Estimates added at 10 Hz | Extra correct quarter-second samples at 1 m / 0.5 m | New wrong samples at either radius |
|---|---:|---:|---:|
| 2026 Hopper QM45 | 0 | 0 / 0 | 0 |
| 2026 San Diego QM14 | 28 | 0 / 0 | 0 |
| 2026 Curie QM8 | 24 | 9 / 9 | 0 |
| 2025 Hopper QM2 | 24 | 0 / 0 | 0 |

Of 12,817 visible hand-labelled samples, 12,336 were correct at 1 m, up from 12,327. At 0.5 m the count rose from 10,881 to 10,890. The number of added estimates is larger than the number of scorable recoveries because of visibility, sampling and distance thresholds. The pass took 0.85 s on first use and 0.11–0.27 s on subsequent writes locally. These are isolated stage times. This check did not rerun detection or the reader. The full replay uses separate roster slots. Delivery tests verify that the estimates cannot claim tracking slots, scoring events, review crops or shooter attribution.

See [whole-match settings](whole-match-jobs.md#fill-missing-robot-positions) to inspect a run or disable the feature. The remaining sections distinguish the selected policy from the offline alternatives.

## What transferred to another game

All four new networks in the strict run saw only 2026 training matches. On 2025 Hopper QM2, combining motion and appearance cut errors from 30 to 9 on 1,558 artificial gaps compared with velocity. On the complete 2025 replay the protected position correction added five correct samples within 1 m and 27 within 0.5 m. Wrong counts on the full paths stayed at 17 and nine. The measured-only 1 m wrong count stayed at ten. One real match from an older game gives limited evidence for a new season.

### Four complete broadcasts

We replayed the saved B1 routine solver output against the same hand labels, video fingerprints, calibration and source clocks. This isolates the change after detection and naming. There are 12,817 visible robot samples at quarter-second intervals. Curie has five annotated robots, so we cannot assess recall for 9066 there. A correct sample requires the correct team within the given distance. A wrong sample means the scorer matched a different team. New wrong counts compare individual samples to the original on the same grid.

| Path treatment | Correct at 1 m | Wrong | Missed | Newly wrong | Correct at 0.5 m | Wrong | Newly wrong |
|---|---:|---:|---:|---:|---:|---:|---:|
| Saved solver | 12,327 | 89 | 401 | 0 | 10,881 | 57 | 0 |
| Linear across gaps | 12,339 | 97 | 381 | 9 | 10,885 | 66 | 9 |
| Gaussian smoothing | 12,342 | 82 | 393 | 1 | 10,912 | 51 | 4 |
| Fill missing only | 12,336 | 89 | 392 | 0 | 10,890 | 57 | 0 |
| Also adjust estimates | 12,337 | 89 | 391 | 0 | 10,897 | 57 | 0 |
| Fill and refine all positions | 12,395 | 79 | 343 | 22 | 10,946 | 49 | 13 |
| Fill and protect nearby robots | 12,360 | 89 | 368 | 0 | 10,940 | 59 | 2 |

The protected correction raised the correct-team rate from 96.18% to 96.43% at 1 m. It added two correct samples each on 2026 Hopper QM45 and San Diego QM14, 24 on Curie QM8 and five on 2025 Hopper QM2. At 0.5 m San Diego lost one correct sample and Curie gained two wrong labels. The longest wrong run at 1 m stayed at 2.25 s. Unrestricted refinement stretched it to 2.5 s. Wrong labels can change without renaming a track because the evaluator matches positions to nearby annotated robots.

With only measured detections included at 1 m, protected correction went from 11,868 correct and 64 wrong to 11,879 correct and 65 wrong. The additional wrong sample was on Curie. Fill-only leaves measurements intact. Its nine gains all came from Curie, even without the crop encoder. We chose the protective limits after inspecting the first run on these matches. These are development results, including the stricter retraining. [All policies and measured-only counts](../benchmarks/robot_motion/paths.csv)

### Finding the same robot again

**Controlled gaps.** At one-second intervals we took six contiguous detections on each side of an artificial gap, hid the interior and ranked at least two same-alliance candidates. A one-to-one spatial match to visible hand annotations within 0.65 m had to identify the origin and a valid return. The ranking sees neither team numbers nor slot indices. The underlying fragments come from already solved tracks. The probes overlap and are conditional on a valid return.

| Time between anchors | Queries | Velocity errors | Learned motion errors | Motion and appearance errors |
|---|---:|---:|---:|---:|
| 0.5 s | 2,045 | 1 | 0 | 0 |
| 1 s | 1,958 | 38 | 21 | 12 |
| 2 s | 1,843 | 187 | 124 | 97 |
| Total | 5,846 | 226 | 145 | 109 |

The velocity rule extrapolates both sides to the midpoint. Combined scoring adds four times the cosine similarity of the two mean visual embeddings to the learned motion logit. Ties share credit. On three unseen renders the same combination made 111 errors against 298 for velocity. [Per-match ranking](../benchmarks/robot_motion/links.csv)

**Real breaks.** Start when a visible run ends or changes slot. Look 0.5, 1 and 2 seconds ahead for candidates with six continuous samples. Keep queries where the origin and every candidate can be assigned to hand labels. Among 721 evaluable queries, 331 lack the right candidate. These are repeated probes of breaks, not 721 independent occlusions. The comparison with saved names includes the full solver's prior identity evidence and uses the same post-solve fragments.

| Decision rule | Links accepted | Correct links | Wrong links | Of which robot absent | Missed returns |
|---|---:|---:|---:|---:|---:|
| Velocity at learned count | 430 | 329 | 101 | 72 | 32 |
| Learned rejection model | 430 | 350 | 80 | 64 | 24 |
| Learned at saved count | 390 | 330 | 60 | 52 | 52 |
| Saved team assignments | 390 | 385 | 5 | 5 | 5 |

For matched counts we rank scores separately per recording and gap duration. Equal counts are an evaluation control. Production would need a calibrated threshold. The new model can abstain, but a high score alone is insufficient. The review tool reports votes without changing names. [Results including confidence thresholds](../benchmarks/robot_motion/breaks.csv)

### Orientation

The model learns yaw changes separately from travel direction so a robot can strafe. We checked the midpoint of a gap against manually reviewed front directions on Curie QM8, SF13 and F1. The checks include selected hard turns. The strongest test removes the gap from camera evidence **before** smoothing, then independently decodes six observations per side from the existing per-frame appearance models. Existing crops, tracks and reference models stay fixed. Only the heading observations inside the gap are withheld.

| Anchor spacing | Checks | Within 15° by shortest arc | Within 15° learned | Errors ≥45° by shortest arc | Errors ≥45° learned |
|---|---:|---:|---:|---:|---:|
| 0.6 s | 192 | 92 | 100 | 33 | 25 |
| 1 s | 178 | 55 | 60 | 74 | 59 |
| 2 s | 156 | 26 | 24 | 103 | 101 |

At 0.6 s the mean error dropped from 28.90° to 24.76°. QM8 added eight within 15°, SF13 added one and F1 lost one. The earlier test using pre-smoothed endpoint angles got 167 vs 136 within 15° on 239 checks. Those endpoints could already contain information from the hidden interval. Use the masked results above. The review tool requires six finite samples on both sides and limits gaps to 0.6 s between anchors. Only the midpoint was scored here. [Angle tests](../benchmarks/robot_motion/rotation.csv)

We also re-cropped three saved simulations (QM116, 118 and 121) and ran the same two RGB heading networks and smoother on each path variant. At unchanged coverage of 22,624 out of 22,848 visible samples, protected correction raised the within-15° count from 21,690 to 21,704 and reduced errors of at least 135° from 241 to 237. Unrestricted refinement reached 216 opposite-facing mistakes but regressed on QM118. The first mixed training run reached 153 opposite-facing mistakes. The result was sensitive to the training roster. [Re-crop results](../benchmarks/robot_motion/heading.csv)

## Training and limitations

The [existing simulations](../scripts/robot_motion/data.py) provide metric trajectories, headings and, where available, projected boxes from FRC Vision Scout. The mixed run used 40 training matches from two games. It shared team 2102 with the 2026 Hopper evaluation. For the strict run we excluded 2025 and removed 2026 training matches sharing an evaluation team number or season-event key. This left 35 training matches with 345,870 robot positions at 10 Hz. Of those, 33 supplied 309,408 usable camera crops. The four simulation checks are 2026 Arc QM47, Johnson QM29, Milstein QM40 and 2025 Championship F1. The last supplies trajectories only. Exclusions apply to the four new models. Existing detector, reader, solver and heading models were frozen with their original training histories.

| New model | Parameters | Training target |
|---|---:|---|
| Motion | 23,482 | Link two local movement histories, interpolate xy with a residual that vanishes at both endpoints, predict error and learn angular motion separately |
| Appearance | 284,444 | Recognize the same robot at two times against its alliance partners with a 64-value embedding and an auxiliary camera-relative angle target |
| Path refinement | 65,619 | Correct noisy 55-sample fragments with synthetic coasts, jitter and temporary switches using a temporal convolutional network |
| Link or abstain | 769 | Score up to three candidates against a no-return choice using motion, displacement, velocity residual and similarity. Of 184,419 training queries, 72,216 lacked the correct candidate |

The motion models use local changes in metres and radians. No game-piece classes, score, named teams or field map enter them. Appearance can still learn the renderer, camera, bumper style and background. Its angle target uses an approximate camera bearing. The crop geometry and 10 Hz sampling are camera and pipeline assumptions. This is track re-identification. It does not read a new team's bumper number or identify a robot's front from scratch.

The gap filter requires two observations per side, a motion score of at least 0.75, a combined score margin of 0.6, predicted midpoint error at most 0.52 m and no proposed point within 0.58 m of a competing robot. Protected refinement suppresses movement within 1.25 m of another robot over ±0.3 s, reaches full strength at 2 m and caps displacement at 0.35 m. An existing wrong identity can survive both filters.

## Review a saved replay

The strict weights ship through Git LFS in `models/robot_motion/`. A standard clone fetches the motion and refinement models. For experimental modes fetch the other two with `git lfs pull -I "models/robot_motion/*.pt" -X ""`. Training ran on the local RTX 3090 with no Vast spend. These commands require local data and new output filenames. Use a full six-team `whole_match.json` on the original source clock. Matching 1080p video and calibration enable visual similarity and link proposals. The generic review command checks the dimensions and frame rate, so the caller still needs to supply the correct recording and camera version.

```bash
models=models/robot_motion
archive=.parallax-dev/b1t1/cloud/results
input="$archive/2026cur_qm8-routine/whole_match.json"
out=$(mktemp -d .parallax-dev/robot-review.XXXXXX)
.venv/bin/python -m scripts.robot_motion.review paths "$models" "$input" "$out/fill.json"
.venv/bin/python -m scripts.robot_motion.review paths "$models" "$input" "$out/protected.json" \
  --policy protected --video data/videos/2026cur_qm8.mp4 --device cuda \
  --calibration web/uploads/calibration_2026cur_main__20261107-123640-609878.json \
  --links "$out/links.csv"
```

The first command preserves every existing robot entry and marks additions as estimated. The second preserves the original coordinates separately. CSV proposals refer to named tracks in the saved solver, with blank indicating no candidate selected. Scores are uncalibrated. The CSV contains every eligible break, including those without hand labels. On Curie QM8 the review command reproduced the benchmark JSON byte for byte and reported 74 disagreements among 466 probes. They are review targets, not confirmed errors.

For a heading sidecar, save `yaw` as a floating array of shape (time, robots) with field angles in radians, NaN for missing and scalar `fps=10`. Split discontinuous clocks before processing. The result contains yaw, fps and a boolean recovered mask.

```bash
.venv/bin/python -m scripts.robot_motion.review heading "$models" input.npz "$out/yaw.npz"
```

## Reproduce the strict run

Use the scorer environment, private D1 manifest and frozen split, the three cached 2025 simulation archives, B1 routine exports, matching local videos, calibrations and existing heading caches. The data builder looks in `.parallax-dev/sim25/cache` for the manifest filenames. Set `PARALLAX_SIM_ARCHIVE` to a second archive directory if the remaining files use the match key without the year plus the file extension. The script checks the original replay's job health and recording identity. No downloads are necessary on the scorer host. Training uses seed 3128. GPU training can vary. In the result files, `strict` is the cross-season experiment and `mixed` preserves earlier comparisons. Blank measured-only columns were not collected in the first run.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
py=.venv/bin/python
base=$(mktemp -d .parallax-dev/robot-train.XXXXXX)
run="$base/strict"
archive=.parallax-dev/b1t1/cloud/results
$py -m scripts.robot_motion.data "$base/sets" --workers 4
$py -m scripts.robot_motion.replays "$archive" "$base/replays"
$py -m scripts.robot_motion.split "$base" "$run"
for model in motion vision refine
do
  $py -m "scripts.robot_motion.$model" "$run/sets" "$run/models/$model.pt"
done
$py -m scripts.robot_motion.association "$run" "$archive" "$run/links.csv"
$py -m scripts.robot_motion.reconnect "$run" "$archive" --train
$py -m scripts.robot_motion.benchmark "$run" "$archive" "$run/paths.csv"
$py -m scripts.robot_motion.rotation "$run" "$run/rotation.csv"
$py -m scripts.robot_motion.heading "$run" "$run/heading.csv"
$py -m pytest -q tests/test_robot_motion.py
```

The CSV timing column covers CPU gap scoring with cached features only. It excludes model loading, replay I/O and all upstream stages. The next useful test is to score anonymous fragments before the solver chooses names, keeping existing digit and lineup evidence fixed. Train on missing returns and same-alliance crossings mined from other real events. Compare at matched coverage on fresh matches with measured-only errors, longest swap and heading accuracy as release checks.
