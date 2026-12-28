# Which side of a square robot is the front?

26 December 2026 · [Experiment code](../scripts/heading) · [Counts by match and team](robot-heading-2026-12-26.csv)

**The simulated robot bodies give enough evidence to recover the front after a hidden turn.** A single starting direction often fails after the first blind spot. This is an offline feasibility result. The shared simulator designs make the visual task easier than identifying the front of an unfamiliar real robot.

## Results on QM116 and QM118

Of 19,920 robot samples, 15,249 met the main-camera visibility criterion. “Correct side” means absolute circular error under 45°. “Within 15°” measures finer accuracy. Both percentages use reported headings as the denominator. Coverage uses all eligible samples. Each row below uses the same main-visible population.

| Heading source | Reports | Coverage | Correct side | Within 15° |
|---|---:|---:|---:|---:|
| Perfect square axes through gaps, first direction known | 15,249 | 100% | 100% | 100% |
| Perfect axes only while visible, first direction known | 15,249 | 100% | 47.33% | 47.33% |
| Learned square axes only while visible, first direction known | 15,249 | 100% | 47.41% | 47.39% |
| Full color, exact centers, offline smoothing | 15,249 | 100% | 99.51% | 99.41% |
| Red/blue mask, replay centers, offline smoothing | 15,049 | 98.69% | 84.23% | 82.42% |
| Full color, replay centers, single frames | 15,049 | 98.69% | 95.06% | 92.05% |
| Full color, replay centers, offline smoothing | 15,049 | 98.69% | **95.86%** | **94.96%** |

The first three rows are controlled tests. We supplied the actual starting direction and, for the first two, the simulator angle modulo 90°. At 10 Hz no consecutive true headings differed by 45° or more. With observations supplied even behind obstacles, the nearest-angle rule therefore always worked. At 5 Hz it fell to 26.27% on 7,622 sampled visible instants even with uninterrupted perfect axes. A single fast turn can leave a persistent quarter-turn error. These rates are specific to the generated motion.

**Reacquisition.** In 63 of 184 main-view gaps, the robot returned at least 45° from the last visible heading. On the first frame back, replay crops with smoothing picked the right side 170 times, the wrong side 10 times and had no position four times. With exact centers they got 182 of 184 right. Choosing the side closest to travel direction with perfect axes and perfect positions got 4,522 of 7,953 moving samples right (56.86%, speed ≥ 0.5 m/s).

**Front references.** We simulated a reviewer labeling one or three visible poses with known direction in the first 20 seconds. We took the middle sample of each equal-count slice, then fit a constant offset in 90° steps per team. Both variants chose zero offset for every test robot. The result after 20 s stayed at 12,849 correct sides in 13,418 reports. This tests the renderer's consistent front convention. It leaves the value of real per-team references open.

**Where errors came from.** The replay model missed the correct side on 623 visible reports. Of those, 432 were 45° to under 135° off and 191 were at least 135° off. On 576 of the 623, the replay position was at least 1 m from the named robot. A confident angle on another robot is still wrong. With no prediction credited for the 200 missing positions, full color with smoothing landed within 15° on **14,291 of 15,249** visible samples (93.72%). On the separate QM121 stress fixture it reached 7,399 of 7,599 (97.37%).

### Can we leave uncertain headings blank?

These rows include **every frame**, including poor visibility. The method never receives a simulator visibility flag to decide whether to report. We chose a concentration threshold of 0.95 on QM114. It removed 50 of 109 visible wrong-side reports there, matching 0.98 while keeping 13 more reports. After reviewing test errors we also tried requiring a main-camera box within 0.5 m of the replay position. That last check is exploratory and needs another holdout.

| Replay policy | Coverage | Correct side per report | Within 15° per report | Wrong sides | Within 15° out of 19,920 |
|---|---:|---:|---:|---:|---:|
| Every available position | 98.02% | 89.44% | 84.37% | 2,062 | 16,475 |
| Concentration ≥ 0.95 | 90.87% | 92.13% | 88.55% | 1,424 | 16,029 |
| Also require a main-camera box | 64.94% | 97.76% | 96.42% | 290 | 12,473 |

Concentration alone still reported 3,362 of the 4,671 low-visibility samples. Only 53.27% of those reports were within 15°. Camera support reduced low-visibility reports to 845, with 64.62% within 15°. A nearby box can belong to another robot. For real replays, let a well-supported camera provide direction, keep the square axes when only those are known and leave unresolved headings blank.

### Three frames to inspect

Times are seconds from the start of the simulation. Angles are rounded field headings. These examples illustrate behavior and were selected after scoring.

| First frame back | True heading | Perfect axes with one starting cue | Full color on replay path |
|---|---:|---:|---:|
| QM118, 9066 at 61.7 s | 279° | 189° | 282° |
| QM118, 11167 at 155.7 s | 299° | 119° | 301° |
| QM116, 8725 at 41.4 s | 148° | 148° | 251° with the crop center 1.21 m off |

**Next real-video test.** Use a fixed chassis feature such as a particular intake or frame member to define each robot's front. Label short sequences before and after occlusions, while strafing and during fast turns. Mark genuinely ambiguous frames as unknown. Hold out whole teams and camera rigs, compare the main and corner views, and report side errors and coverage together. Keep heading out of identity assignment and scouting metrics until this transfers.

## What a camera can see

A perfect square has the same outline at 15°, 105°, 195° and 285°. Projecting it into another calibrated view preserves this ambiguity. A known rectangle can distinguish the long and short axes when the image resolves their difference. It still has two interchangeable ends. Identical chamfers or rounding at all four corners preserve the square's symmetry.

Here, “front” means the simulator's positive robot x axis. Field yaw increases counterclockwise from the field's positive x axis. In a broadcast we would need a definition for each team, such as the intake side in a known configuration. A rotating turret can point somewhere else. Driving sideways or backward makes travel direction a poor substitute.

If we know the front once, we can follow the closest of the four candidates while the robot turns **less than 45° per observation**, allowing margin for angle error. A hidden turn can move it into another quadrant. Later square edges alone cannot tell us which turn occurred.

## Experiment

We reused eight MantaSim broadcasts from the same Hopper camera rig, including the [previous corner study fixtures](whole-match-corner-holdout-2026-12-20.md#new-simulations). Every chassis had a 34 × 34 inch outer bumper. We sampled every third frame of the 30 fps interlaced videos, giving 10 updates/s for 166 s. We used the main panel only for heading. Existing Parallax paths draw on multiple views.

| Purpose | Recordings | Use |
|---|---|---|
| Train | QM95, 96, 103, 106 | 19,891 visible samples. Removed all development, test and stress team numbers as training targets. |
| Development | QM114 | Check crops and choose the reporting threshold. |
| Test | QM116, 118 | Twelve robots with different team numbers. Primary comparisons. |
| Stress | QM121 | One robot with just two numbered faces. Kept separate. |

The split tests new trajectories, teams and bumper variations within a single renderer. The meshes share design conventions. These simulations have appeared in prior position and identity studies. The samples within a track are correlated. No real heading labels, non-square bases or new camera rigs were scored.

### How the estimates work

1. Take a 64 × 64 crop spanning about 1.8 m, centered 0.30 m above the field. Normalize view direction and scale from the camera and the supplied x,y position. Compare exact simulator centers with previously saved whole-match Parallax positions, including their estimates and identity errors. For the second arm, join by reported team and exact video frame without truth-based reassignment. Check recording fingerprint, clock and roster.
2. Train a small convolutional network to predict sine and cosine at one, two and four times the camera-relative heading. The fourth pair represents square alignment, the second distinguishes perpendicular axes and the first gives direction. At prediction time only the crop and camera bearing are needed. The angle label, ordered bumper corners and visibility flags stay out of the network inputs.
3. Compare full color with a separate network trained on a binary red-or-blue dominance mask. This mask retains number cutouts, colored mechanisms and background objects. It is an imperfect proxy for bumper information. Both networks use 30 epochs with position, scale, reflection, intensity and color augmentation. Average the outputs from seeds 41 and 42.
4. Rotate those predictions into field coordinates. Combine evidence over 72 possible headings with a forward and backward pass over each team track. A mixture of small turns, wider turns and occasional resets lets the estimate change sides. Missing crops contribute equal evidence in every direction. The reporting score measures angular concentration of the result. It is not a calibrated probability.

Visible means the simulator estimates that at least half the bumper sample points are visible in the main panel. That estimate can miss rail, post or overlay occlusion. The visual method processes the full sequence without access to this flag. It uses future frames and is intended for offline replay.

## Reproduction

Run from the checkout root with the private archived recordings, aligned truth pairs and saved whole-match `paths.json` and `inputs.json`. Directory conventions and match numbers are in [prepare.py](../scripts/heading/prepare.py). The scripts operate independently of the scorer and leave all original recordings and replays untouched. Choose a fresh output directory for each run.

```bash
out=.parallax-dev/heading
.venv-ci/bin/python -m scripts.heading.prepare .parallax-dev/hindsight "$out"
```

For training, copy only `scripts/heading/train.py` and the generated `train.npz` to a private GPU workspace. Run `python train.py .` with NumPy and CUDA PyTorch on a GPU with bfloat16 support. Return `rgb-{41,42}.npz` and `mask-{41,42}.npz` to the output directory. The experiment used PyTorch 2.6.0 with CUDA 12.4 on Vast.ai. Small training differences across runs are possible.

```bash
.venv/bin/python -m scripts.heading.predict "$out" 114
.venv-ci/bin/python -m scripts.heading.evaluate "$out" --dev
.venv/bin/python -m scripts.heading.predict "$out" 116 118 121
.venv-ci/bin/python -m scripts.heading.evaluate "$out" --archive .parallax-dev/hindsight
source .venv-ci/bin/activate
bash tests/cpu.sh
```

The archive option checks the detection trace hash and frame numbers. Omit it to skip the box check. The final CSV contains counts and median errors, including square alignment error modulo 90°. Groups overlap. Pool the test matches within one group and method at a time. The archived runs, weights and crops stay private.
