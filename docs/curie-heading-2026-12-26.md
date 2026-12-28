# Robot headings on Curie qualification 8

26 December 2026 · [Simulation study](robot-heading-2026-12-26.md) · [Reference labels](../scripts/heading/curie_views.csv)

**Off by default.** The scorer can now [track orientation for a replay](#orientation-in-the-scorer). The results below describe the original offline studies. See [Reproducing recovery](#reproducing-recovery) for the full experimental pipeline.

**Team-specific images helped resolve which side faces forward. The corners mostly filled gaps.** On the same four-way choice, transferring the simulation model directly got 21 of 64 reports right. Using images from five other Curie matches raised that to 51 of 68 with the main view alone. Adding both corner views raised it to 53 of 68. The small sample leaves the gain from the extra cameras uncertain.

## Orientation in the scorer

Select **Track robot orientation** before **Analyze Video**. For a headless job pass `--config-json '{"robot_orientation":true}'`. The server default is `ROBOT_ORIENTATION=0`. An enabled job records the HUD draw list even if `hud_post_render` is off. The extra work runs after final team labels and leaves scoring, live preview and raw robot positions unchanged.

Open the replay and use **Bumper wireframes** to switch between the original HUD and style #4. **Video** downloads the selected version. The yellow edge marks the estimated intake. A white outline alone shows the square's angle modulo 90°. The renderer omits a robot when no camera supports an estimate. If the pass fails or no camera has a 3D pose, the standard replay stays available.

**Orientation JSON** downloads the per-frame estimates. Each entry identifies the source frame, slot and team when known. Angles increase counterclockwise from field +X. `axis_deg` is in [0, 90) and `heading_deg` is in [0, 360) or null. The HUD render directory holds `hud.mp4`, `hud.orientation.mp4`, `orientation.json` and the coverage counts in `render.json`. Re-render after identity edits to update both videos and the estimates.

The scorer samples at replay cadence, fits a nominal 0.86 m square to alliance fabric and combines calibrated main and corner views. It uses the motion-assisted decoder with source-frame timing and gates the yellow edge on sustained directional evidence. It can reacquire a visible bumper during a tracker coast. Fast turns between samples, a mistaken team label, occlusion and unusual chassis shapes can still cause errors. The offline experiments also used denser video samples, fitted dimensions and additional image matching.

### Local reference packs

No reference pack is needed for the white outline. A yellow edge requires a local team model. From a trusted training directory containing `views.npz` with source match suffixes and zero-based team indices plus the three `curie_fit` weights, supply the team numbers in training order. For the Curie [playoff split](#two-held-out-curie-matches), run once per pack from the checkout root.

```sh
for pack in first second; do
    python -m scripts.heading.appearance ".parallax-dev/heading/holdout/$pack" \
        2026cur 3197 5193 7028 166 5907 6369 254 6800 8613
done
```

This copies the weights and source list into the ignored `data/orientation/` directory on this scorer. Selection uses the latest eligible pack. Every source must precede the target in the same event's match order because all team outputs share an encoder. The job needs a recognized match key. QM8 therefore gets only square angles with these playoff packs. Other hosts need their own local installation.

## What the arrows show

The local replay covers 2 min 47.5 s from source frame 360 through the end of play. Open `Curie-QM8-Replay.html` in `.parallax-dev/heading/cur8/`. Keep `Curie-QM8-Heading.mp4` and `Curie-QM8-headings.csv` beside it for the synchronized broadcast and data download. The field works by itself. Use the dropdown to compare five variants at the same time. Selecting a team emphasizes its arrow. The broadcast and CSV use the three-camera model with QM8 references.

- Yellow points toward the visually identified intake or hopper side. This convention could differ from the team's drivetrain zero. Turret direction and travel direction are separate quantities.
- Gray holds the last estimate through up to 0.5 s of weak evidence. A dash means no heading. The team display identifies the strongest contributing view. The broadcast projects the same heading through each camera and scales arrows for readability. A projected location can fall on an obstacle when a robot is hidden.
- The field uses 0° toward the red wall on the right and 90° up. The CSV samples all five tracks at 10 Hz. The MP4 interpolates to 30 fps and omits audio.
- Team 9066 appears on the scoreboard. Neither the reviewed positions nor the saved tracks established a reliable sixth path. The replay covers 3128, 6773, 2637, 2724 and 6497.

## What worked

All variants use the same 71 visual checks, sampled at 20 times spaced eight seconds apart. We marked directions by eye on readable views, including five from corners. The entire set of check times was excluded from training. Correct side means absolute circular error under 45° against this rough estimate. Quarter-turn errors are 45° to under 135°, and opposite errors are at least 135°. A held estimate counts as a report. These checks favor visible robots and share an annotator, teams and venue with the training images. There is no gyro reference.

| Training images | Inference cameras | Reports / 71 | Correct side | Quarter-turn | Opposite | Median error |
|---|---|---:|---:|---:|---:|---:|
| Simulation | Main | 64 | 21 | 39 | 4 | 64° |
| Other Curie matches | Main | 68 | 51 | 13 | 4 | 29° |
| Other Curie matches | All three | 68 | 53 | 12 | 3 | 28° |
| Other matches and QM8 | Main | 65 | 54 | 7 | 4 | 21° |
| Other matches and QM8 | All three | 69 | 57 | 9 | 3 | 21° |

Across all 8,380 robot samples, including occlusions, the final model provided 6,130 fresh headings and 810 brief holds. It left 1,440 blank. The main camera alone reported on 74.1% of samples, compared with 82.8% using all three. Coverage across the whole match does not measure correctness.

Of the 65 checks with main-camera estimates, adding corners changed one correct side to wrong and one wrong side to correct. The four extra reports included three correct sides and one error. Here are the replay bookmarks, in elapsed time.

| Time | Team | Three-camera result with QM8 references | Visual estimate |
|---|---:|---|---:|
| 0:21.5 | 2724 | Right corner recovered 181° behind the hub | ≈181° |
| 0:29.5 | 2637 | Left corner recovered 181° | ≈174° |
| 0:13.5 | 2637 | Right corner supplied a wrong 347° | ≈227° |

The main camera alone was blank at all three instants with QM8 references. At 0:29.5 the model trained solely on other matches changed from 280° to 184° when it gained the left view. At 0:13.5 the right view made that model worse.

Teams 6773 and 2637 accounted for 11 of 12 wrong sides in the rendered version. The per-team correct counts were 12/13 for 3128, 9/16 for 6773, 9/13 for 2637, 15/15 for 2724 and 12/12 for 6497. Before use in scouting, validate those two harder robots with independently labeled turns and frozen references from earlier matches, then repeat on unreviewed tracker positions.

## How it works

We used the cached 60 fps broadcast, three pinned calibrations and reviewed XY positions, including estimated positions during occlusions. Outside the annotated intervals we used the saved Parallax paths, with no new visual observation when a position was missing. The field can still show the last interpolated location. Neither the recorded positions nor the QM8 reference set are available in this form during a live match. No scorer defaults changed.

1. Inspect team photos and mark a camera-relative direction on broadcast crops using visible mechanisms. The separate-match training set contains 421 main-camera references from QM50, QM56, QM18, QM16 and QM57 respectively for 3128, 6773, 2637, 2724 and 6497. These matches occurred after QM8. The expanded set adds 218 directed QM8 views, 87 synchronized corner crops labeled from the main view using camera geometry, and 162 usable rejected examples for visibility training.
2. Fine-tune three copies of the simulation RGB encoder with separate outputs for each team. Train on first, second and fourth angular harmonics plus crop readability. The first harmonic provides a directed heading. A symmetric square outline alone cannot identify the front. The direct simulation baseline uses one frozen model and lacks the team outputs and readability training. Only comparisons within a training variant isolate the camera change.
3. Rotate the direction estimates to field coordinates. For a corner to contribute, a nearby bumper detection must have matching color and either the right number or no number. Downweight unnumbered boxes. Combine vectors by strength, allowing contradictory observations to cancel. A causal filter smooths the result at 10 Hz. The overlay and field replay interpolate the short arc between estimates. This is offline playback with a causal heading filter, without an end-to-end latency measurement.

## Reproduction on the scorer

Use the working tree with the six cached videos, matching `.parallax-dev/cur22/pulled` replays, corner observations and recovered paths in `.parallax-dev/hindsight/unseen-dec20/corners`, reviewed QM8 position files and the simulation weight archive `rgb-41.npz`. The scripts verify the video and calibration versions. Keep the local inputs and outputs private.

```bash
umask 077
W=.parallax-dev/heading
D=$W/cur8
python -m scripts.heading.curie 8 50 56 18 16 57
python -m scripts.heading.curie_refs
python -m scripts.heading.curie_refs --other-only
```

For each fit, place `train.py`, `curie_fit.py`, `rgb-41.npz` and the chosen `views.npz` in an isolated CUDA job and run `python curie_fit.py .`. Return the three numbered `curie-*.npz` files to `$W` for the expanded set and `$D/other` for the other-match set. The following commands generate the comparison and replay. The last command can run separately with just the muted video, overlay archive, renderer, NumPy, OpenCV and FFmpeg.

```bash
python -m scripts.heading.curie_track
python -m scripts.heading.curie_track "$D/other"
python -m scripts.heading.curie_export
python -m scripts.heading.curie_replay
ffmpeg -v error -i data/videos/2026cur_qm8.mp4 -map 0:v:0 -an -c:v copy -map_metadata -1 "$D/game.mp4"
python -m scripts.heading.curie_render "$D"
```

Vast.ai listed roughly $0.13 in charges for simulation and this follow-up at the 21:05 UTC check, within the shared $3 limit. The billing view continued to update after removal. We removed all six rentals, including one that timed out during startup. Vast.ai handled training and the long render. A short local replacement of the final video segment extended the replay through 0:00.

## Brackets and wireframes

The follow-up uses two of the five proposed bumper styles. Both full videos use the same recording, positions, masks and camera geometry. Each is a muted 1920 × 1080 H.264 file at 30 fps with 5,025 frames.

| File under `.parallax-dev/heading/cur8/` | Purpose |
|---|---|
| `Curie-QM8-2-Brackets.mp4` | Corner brackets leave the center of the robot clear. Yellow brackets and a chevron indicate the estimated intake. |
| `Curie-QM8-4-Wireframe.mp4` | A raised outline and transparent alliance-colored sides show the bumper volume. Yellow marks the estimated intake edge. |
| `Curie-QM8-Bumpers.html` | Keep beside the two videos. Press 2 or 4 to compare the same instant, or jump to 0:31 for all five robots in the main view. |

The renderer fits an approximate 0.86 m square to each track. It uses the broadcast calibration to project corners at three heights and checks nearby fabric colors for a small correction to the main-camera position and angle. The fit treats 6497's intake as open. Team dimensions and front conventions are estimates. The heading check results above describe the input tracker, before this visual adjustment.

When the front is uncertain, a white outline can still show the square's orientation modulo 90°. The renderer can interpolate these axes across gaps. It omits markers without adequate visual support and uses the field model to suppress main-view markers behind hubs. Corner markers rely on nearby detections or number reads. Overlapping robots, people and partial occlusions can still cause brief misalignment.

To regenerate the poses from the local study files, run `python -m scripts.heading.bumper_track` at the checkout root. For a render, place `bumper_render.py`, `bumper_style.py`, the resulting `bumper-poses.npz` and `game.mp4` in a working directory. Run `python bumper_render.py .` with NumPy, OpenCV and FFmpeg. The two encoders share the same deinterlaced frames.

## Revised wireframe comparison

Open `Curie-QM8-Wireframe-Compare.html` beside the original and revised #4 videos, or extract the matching ZIP first. Press **1** for original and **2** for revised. The buttons below the video pause at the selected moment. Both videos cover the same five robots, frames and camera panels. The original is unchanged.

| Playback time | What to look for |
|---|---|
| 0:13.5 | On the right, 2637's yellow edge moves by roughly a quarter turn toward the visible intake. |
| 0:52.0 | The revised outline stays on 3128 during a six-frame dropout. |
| 1:09.5 | On the left, 6773's error falls from 92° to 28°. |
| 1:25.5 | The far red robot, 2637, recovers from a near 180° error. |
| 2:21.5 | Both versions still put 2637's intake on the opposite side. |

### What changed

1. **Team references.** We added [332 labeled views](../scripts/heading/refine_views.csv) from QM30, 40, 46, 69, 92, 106 and 124. The archive now holds 1,058 directed views and 162 rejected views. Training balances camera angle and the amount of yellow near the robot as a rough proxy for hopper fill. Balls on the floor can confound that estimate. The new model alone made 55 correct calls in 68 reports using the earlier filter. We combined the original and retrained models with a direct comparison against each team's reference images using spatial DINOv2 features and kernel ridge regression.
2. **Bumper dimensions.** We fit a length and width per team from 2,038 visible fabric spans in the main camera. We excluded 0.2 s around check times and tested the measurements on alternating five-second blocks. Only 6497 improved in median span error on the selected test blocks. The render shrinks unreliable fits toward the original 0.86 m square. The resulting length × width in metres was 0.865 × 0.819 for 3128, 0.843 × 0.862 for 6773, 0.869 × 0.859 for 2637, 0.885 × 0.840 for 2724 and 0.819 × 0.898 for 6497. Treat these as approximate overlay sizes. Only 38 usable spans supported 2637.
3. **Offline heading.** A forward pass scores directions every 5° at 10 Hz, combining first, second and fourth angular harmonics across the three cameras. A backward pass selects a consistent trajectory and then lightly smooths the unwrapped angles. We retain the original main-view fabric position correction, with smoothing. The new trajectory supplies the angle. This pass needs future frames and may smooth out fast real turns.
4. **Short dropouts.** We bridge up to six frames at 30 fps with at least three supporting frames on either side. Reject large changes in position or heading and avoid filling main-camera gaps behind hubs. Direction and outline visibility have separate masks. A blank front still yields a square when the robot is visible.

### Results on the same visual checks

We projected the top wireframe corners back to the field at 0.21 m and measured the direction from the rear to the yellow edge, preferring the main panel when available. This includes the original renderer's angle adjustment. Both versions reported at the same 69 of 71 checks. The checks informed model choices, and some nearby QM8 samples supplied references. These are development results on reviewed tracks, without independent gyro truth.

| Measurement | Original #4 | Revised #4 |
|---|---:|---:|
| Correct side, under 45° | 57/69 | 60/69 |
| Within 15° | 31/69 | 45/69 |
| Median absolute error | 18.8° | 9.4° |
| Quarter-turn errors | 9 | 7 |
| Opposite errors | 3 | 2 |
| Main-view changes of at least 60° in 0.1 s | 18/5,713 | 0/5,827 |
| Internal gaps up to 0.2 s with no outline in any camera | 77 | 30 |

The three newly correct calls came from 2637 twice and 6773 once. The two teams still account for eight of the nine misses. The last two rows describe display continuity across the entire match. They cannot establish whether a smoothed turn or filled position is correct. The dimension check was mixed, so a measured chassis footprint would be more useful than a more flexible fit on this footage.

### Reproduce the revised render

Start with the baseline files above, the seven extra cached videos, their saved replays and calibrations, and the cached `facebook/dinov2-small` model. From the checkout root, run `python -m scripts.heading.refine_refs --harvest`. Repeat the isolated CUDA training step with `$D/v2/views.npz` and return the three weights to `$D/v2`. Then run the following in the scorer environment.

```bash
python -m scripts.heading.curie_track "$D/v2"
python -m scripts.heading.reference_match
python -m scripts.heading.bumper_dimensions
python -m scripts.heading.wireframe_refine
python -m scripts.heading.wireframe_compare
```

Use the same isolated render setup with `$D/v2/bumper-poses.npz` and the original muted `game.mp4`. Run `python bumper_render.py . --refined`. Return `Curie-QM8-4-Wireframe-v2.mp4` to `$D` and copy `scripts/heading/wireframe_compare.html` to `$D/Curie-QM8-Wireframe-Compare.html`. The revised MP4 passed a full decode. We checked both videos against their own projected overlays at 13 timestamps, including the last frame, and verified switching during playback and while paused.

## Following fast turns

The 10 Hz offline filter could reward a slow reversal even when the video showed a continuous spin. At 0:13.17–0:14.57, team 2724 turns almost a full revolution. Version 2 swept through an 84° range and ended 38° clockwise from its starting angle. The new path follows a 327° counterclockwise turn in field coordinates. The brief overlap with 3128 still makes the exact angle hard to judge.

Open `Curie-QM8-Fast-Turns.html` next to both #4 videos to compare v2 and v3 at the same instant. Press 1 or 2 to switch, select ¼ speed, or step through paused frames with the left and right arrows. `Curie-QM8-Turns-Slow.mp4` shows three synchronized close-ups. Watch 2724 around 0:14, 6773 around 0:30.5 and a remaining lag on 3128 near 1:21.7.

### What changed in v3

- Evaluate the two existing networks and team image matcher on all 30 output frames per second. The shared crops at 10 Hz must match v2 exactly. The tracked XY positions and the corner detection support still come from a 10 Hz timeline.
- Track pairs of features in the main view with forward and backward optical flow. A sideways drive can move the entire bumper across an image. We use differences in vertical motion between the robot's left and right sides, corrected for camera elevation and bearing, to estimate signed rotation. The colored bumper gets more weight than the upper chassis.
- Score 120 angles and 13 angular velocities per frame. Penalize abrupt changes in turn rate and allow a steady turn to continue through short periods of weak image evidence. The velocity grid extends to ±540°/s. The motion weighting is empirical.
- Blend back to v2 during quiet intervals. A disagreement of 42° or more needs sustained visible motion that supports the new direction. Keep exactly the same per-panel visibility, front availability, locations, dimensions, camera geometry and drawing style. The algorithm still needs future frames.

### Comparison

We marked [159 approximate intake angles](../scripts/heading/turn_checks.csv) by eye between the 10 Hz training timesteps. We measured the yellow edge from the projected corners in the main view. Both versions showed a heading on 157 frames. The first ten turns informed development. After freezing v3, we reviewed six more readable turns selected from intervals where v2 already showed movement. These comparisons use the same match and nearby images. Consecutive frames are correlated and the visual angles have no gyro validation.

| Sample | Reported | v2 mean error | v3 mean error | v2 errors ≥45° | v3 errors ≥45° |
|---|---:|---:|---:|---:|---:|
| Ten development turns | 99/99 | 18.2° | 8.6° | 12 | 1 |
| Six additional turns | 58/60 | 10.4° | 9.6° | 2 | 2 |
| All selected turns | 157/159 | 15.3° | 9.0° | 14 | 3 |

The largest gains came from the 2724 spin and the start of 6773's turn around 0:30. Some previously good turns got slightly worse. Across the original 71 wider checks both versions still chose the correct side on 60 of 69 reports. Median absolute error went from 9.4° to 9.5° and the number under 15° went from 45 to 43. Validate especially near field edges, during occlusion and on fast turns from other events before adopting this for scouting.

### Reproduction

Continue from the v2 study with both sets of weights, the cached DINOv2 model, original muted broadcast, calibration files and 10 Hz tracker data. The steps below write separate results under `$D/v3`.

```bash
python -m scripts.heading.turn_samples
python -m scripts.heading.turn_flow
python -m scripts.heading.turn_track
python -m scripts.heading.turn_evaluate
```

Use the same isolated renderer with `$D/v3/bumper-poses.npz`, `game.mp4`, `bumper_style.py` and `bumper_render.py`. Run `python bumper_render.py . --turns`. Return `Curie-QM8-4-Wireframe-v3.mp4` to `$D`, copy `scripts/heading/turn_compare.html` to `$D/Curie-QM8-Fast-Turns.html` and run `python -m scripts.heading.turn_reel` from the checkout root with Pillow and FFmpeg installed.

## Two held-out Curie matches

We tested the #4 wireframe on Playoff 13 (`2026cur_sf13m1`) and Final 1 (`2026cur_f1m1`). The [reference list](../scripts/heading/holdout_refs.csv) comes entirely from Playoffs 3, 7, 9 and 11. Each of the nine teams has reference images from two earlier matches. Neither test contributed examples to the other. The split checks both match keys and recording hashes.

We trained two sets of three networks from the simulated encoder. The first set used Playoffs 3 and 7. The expanded set had 731 labeled main views, 17 synchronized corner views and 169 rejected crops for the quality model. The image matcher also used this expanded set, limited to the six teams in each test. The pipeline used automatic team positions, camera calibrations, visible bumper spans and optical flow from each test recording. It used no reviewed trajectories. As in QM8 v3, the decoder looks ahead and runs offline.

Open `Curie-Playoffs.html` in `.parallax-dev/heading/holdout/`. Both full-length MP4s and the CSV should be beside it. The yellow edge marks the estimated intake. Select **Next miss** to cycle through errors and unavailable headings.

| Match | Correct side among reported checks | Median error | Errors 45° to <135° | Errors ≥135° | Outline time | Heading time |
|---|---:|---:|---:|---:|---:|---:|
| Playoff 13 | 49/53 | 8.8° | 3 | 1 | 70.0% | 64.0% |
| Final 1 | 50/55 | 9.9° | 5 | 0 | 74.8% | 69.1% |

We inspected the main view every ten seconds from 0:04 to 2:44. Of 204 team and time combinations, 109 had [readable intake estimates](../scripts/heading/holdout_checks.csv) recorded before scoring. The main view showed a heading on 108. We projected its yellow edge back onto the field and compared with the manual estimate. Of these, 80 were within 15° and 99 were under 45°. The median absolute error was 9.3°. The earlier 10 Hz decoder also got 99 correct, with one more in Playoff 13 and one fewer in Final 1. This sampling cannot establish how well either method follows rapid turns.

The percentages in the last two columns include all six robots over all 5,025 frames per match, including occlusions and missing tracks. Each robot counts once per frame even if several panels show it. When an outline appeared, it had a yellow edge 91.4% and 92.5% of the time respectively. Corner panels alone supplied 257 and 920 robot frames with a heading. The manual checks favor readable robots and have no gyro ground truth. Unlike the QM8 study, the test includes position and identity errors from automatic tracking. Both matches use the same venue and known teams, so these results say little about unseen robots or other camera layouts.

Teams 166, 5907 and 6369 changed from red in Playoff 13 to blue in Final 1. Across those matches 166 passed 22/22 checks and 5907 passed 10/10, though 5907 had a heading for only 46.4% of Final 1. Team 6369 went from 8/9 to 4/7. Inspect Final 1 at 0:14, 2:24 and 2:44 for its quarter-turn errors. Playoff 13 at 0:54 has the only observed reversal, on 3197.

The player also offers nine short turns at quarter speed. We looked for strong, consistent optical flow over 0.6 s in each automatic track and checked the raw crops visually. We excluded three clips dominated by occlusion or a field edge. These examples are separate from the accuracy sample. On 6369 at 2:20.7 in Playoff 13, the 10 Hz estimate levels off early. Across the central 0.8 s the estimated rotation relative to the camera was 145° clockwise in the earlier decoder and 208° clockwise in v3. Both are model outputs. The 8613 turn at 1:35.6 in Final 1 illustrates how a person in the foreground can obscure the last part of the turn.

### Reproducing the playoff test

Use the six cached broadcasts, their matching replay metadata, draw records, SHA files and pinned camera versions under `.parallax-dev/cur22`. Run from the repository root with FFmpeg, the scorer environment, the simulation weights and cached DINOv2-small.

```bash
H=.parallax-dev/heading/holdout
python -m scripts.heading.holdout_data sf7m1 sf3m1 sf9m1 sf11m1
python -m scripts.heading.holdout_samples
python -m scripts.heading.holdout_refs
for m in sf13m1 f1m1; do
    ffmpeg -v error -i "data/videos/2026cur_${m}.mp4" -map 0:v:0 -an -c:v copy -map_metadata -1 "$H/$m/game.mp4"
done
python -m scripts.heading.holdout_infer match
```

Fit each of `$H/first/views.npz` and `$H/second/views.npz` in a separate directory with the same `train.py`, `curie_fit.py` and `rgb-41.npz` as above. Run `python curie_fit.py .` on CUDA and return each set of three `curie-*.npz` files to the corresponding directory.

```bash
python -m scripts.heading.holdout_infer cnn
python -m scripts.heading.holdout_track
python -m scripts.heading.holdout_report
```

Only the report reads evaluation labels. For each isolated render, copy the muted `game.mp4` and matching `bumper-poses.npz` to the corresponding match directory beside the two renderer modules. Run `python bumper_render.py sf13m1 --match SF13` and `python bumper_render.py f1m1 --match Final1`. Return both MP4s to `$H`.

## Recovering a heading after occlusion

Playoff 13 and Final 1 now serve as development matches. We held the recording, calibration, six-team rosters, #4 renderer, 30 Hz sampling and fitted bumper sizes fixed. We reused the networks and reference images from Playoffs 3, 7, 9 and 11. Neither target match supplied training or reference images. Only the report reads the two sets of evaluation labels.

Open `.parallax-dev/heading/holdout/recovery/Curie-Recovery.html` with the four videos alongside it. Choose a robot and time, then press **1** or **2** for the original or recovery version. The numbered tag locates the comparison even if the original tracker had no heading. **Replay 3 s** plays the surrounding action.

### What changed

1. Match anonymous detections across time by comparing all six assignments of three same-alliance slots. Use both earlier and later names to check continuity. Leave ambiguous assignments blank. A numbered corner detection can also provide a position. Interpolate across at most a second of plausible motion to propose a search area.
2. Check each proposed view against visible fabric and the same team models. Reject projections behind hubs, foreground robots or the broadcast banner. A width and brightness test helps reject painted ramps that passed the initial color check. An interpolated position by itself cannot add an outline.
3. Use the additional accepted views and optical flow to estimate heading and angular velocity. Rotate observations into the moving robot frame to pool directional evidence before and after the gap. A quarter-turn conflict near an existing heading can leave a short unmarked interval. The tracker uses future frames and remains offline.

### Paired results

| Measure | Playoff 13 original → recovery | Final 1 original → recovery |
|---|---:|---:|
| Heading coverage across all six robots | 64.0% → 70.0% | 69.1% → 75.5% |
| Added heading time, summed across robots | 60.1 s | 64.5 s |
| Internal heading gaps ≥0.5 s | 104 → 89 | 114 → 97 |
| Main heading on first frame back | 43/88 → 61/88 | 41/82 → 55/82 |
| Main heading within 0.2 s | 70/88 → 80/88 | 61/82 → 70/82 |
| Correct side among reports on readable returns | 11/15 → 18/23 | 13/13 → 15/17 |
| Correct side on the original ten-second checks | 49/53 → 49/53 | 50/55 → 50/55 |

Coverage uses all 30,150 robot frames per match and counts each robot once even when several views show its heading. All previously displayed headings stayed available. Of the 3,737 added robot frames, 915 showed a heading only in a corner panel. Camera availability differs from heading accuracy.

A return begins with three consecutive 10 Hz main observations after an internal gap of at least five missing samples for the team. Both versions use the same input events. Some gaps come from missing identities or detections. We have no independent timestamps for physical occlusions. The mean wait for a visible main heading fell from 193 ms to 101 ms across 170 returns, capping waits at one second. Cases without a heading in the first second fell from 16 to 9. These are replay timings, independent of processing speed.

We sampled 36 returns per match at evenly spaced ranks in time, two output frames after the first detection. We could estimate the intake side in 47 of 72 [raw views](../scripts/heading/recovery_checks.csv). We marked the angles before comparing outputs. Dashes denote unreadable views. Correct reports increased from 24 to 33 of 47. Three of the 12 new reports disagreed by at least 45°, on 3197 in Playoff 13 and 166 and 6800 in Final 1. Accuracy conditional on a report fell from 24/28 to 33/40. None of the previous reports switched correctness on these checks. The visual angles are approximate and the 47.8° error is close to the threshold. This sample does not measure the correctness of every new gap or corner-only heading. Closely overlapping teams, large position errors, edge clipping and coincident field colors remain risks.

### Reproducing recovery

Continue from the previous playoff test with the same private local inputs, frozen weights, queries and poses. The recovery pass writes to a new directory. The inference step uses the cached DINOv2 model and CUDA.

```bash
python -m scripts.heading.recover_views
python -m scripts.heading.recover_infer
python -m scripts.heading.recover_evidence
python -m scripts.heading.recover_track
python -m scripts.heading.recover_overlay
python -m scripts.heading.recovery_report
```

Repeat the two isolated playoff renders with the original muted source videos and the new `recovery/<match>/bumper-poses.npz` files. Append `-Recovery` before each new MP4 extension and place the originals and the new pair beside `Curie-Recovery.html`. The CSV lists all 170 returns. Waits of 30 frames indicate no heading in the first second. A blank manual angle means unsampled, and a missing error means there was no readable angle or no main heading.
