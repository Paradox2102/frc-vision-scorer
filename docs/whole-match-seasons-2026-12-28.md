# Whole-match tracking across seasons

28 December 2026 UTC · [How to reproduce a pair](whole-match-jobs.md#reproduce-a-paired-run)

**Detector tracking worked beyond 2026.** On the labelled 2025 broadcast, it finished 34% sooner than selective SAM 3. Both used the whole-match solve. The detector scored 2,884/2,960 correct (97.43%) in 726 s with nine wrong names. SAM 3 scored 2,875/2,960 (97.13%) in 1,094 s with 22 wrong names. Each backend ran once with the corrected projection limits.

These experiments saved solver paths separately from the upstream labels. [New jobs](whole-match-jobs.md) now use the detector and whole-match paths for replays, scoring and exports. SAM 3 masks are available on demand. On the same 2025 recording those labels were 80.44% correct with the detector and 83.07% with SAM 3. Validate downstream credit before changing the default.

## Earlier games

The same detector and whole-match solver ran on all three games. The broadcasts used saved camera fits, with no detector retraining or per-match changes to the solver. The table reports the number of times the right team was within 1 m of the reference. The measured column excludes short gaps filled by interpolation.

| Recording | Reference positions | Ordinary labels | Measured paths | All paths | Wrong team | Misses | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2025 Hopper QM2 | 2,960 | 2,381 | 2,809 | **2,884** | 9 | 67 | 726 |
| 2024 Curie QM2 | 26 spot checks | 18 | 20 | **25** | 0 | 1 | 530 |
| 2023 Curie QM2 | 29 spot checks | 19 | 25 | **27** | 0 | 2 | 740 |
| 2025 Manta Sim QM5 | 3,750 | 1,773 | 2,001 | **2,305** | 52 | 1,393 | 619 |

**2025 REEFSCAPE.** Hopper scored 97.43% with both corners available before the endgame layout change. A fixed 16.55 m projection limit had excluded legal bumper readings on the 17.548 m field. [Panel projection](../web/field/hindsight/panels.py) now uses the field dimensions for the camera calibration. The original run scored 2,871 of 2,960, with four wrong teams and 85 misses. Of 12 reference positions beyond 16.55 m, four were correct before the change and seven after. The repeat used the same settings and frames. Ordinary labels also varied between runs, so the exact effect on accuracy remains uncertain. [Regression cases](../tests/field/test_hindsight_panels.py) check the field boundaries directly.

**2024 CRESCENDO and 2023 CHARGED UP.** Before inspecting the paths, we marked identifiable robots at 20, 45, 70, 95, 120 and 145 seconds into each recording. We used bumper numbers and distinctive mechanisms across the views to estimate footprint centres in the main view, then projected those points through the saved calibration. We omitted unclear robots. The spot checks share camera geometry with the tracker and favour readable robots. They cannot estimate whole-match accuracy. At 0.5 m the counts were 23/26 and 21/29 respectively.

- In 2024, both corner cameras failed motion checks. The main view yielded paths for the five robots observed. The sixth roster entry, 9564, was marked disqualified in the event record and received no path.
- In 2023, the red alliance appeared on the left. Both corner fits passed and all six teams received paths.
- Both broadcasts used saved main-camera fits without automatic orientation confirmation. The countdown detector missed autonomous, so the scorer processed from source frame 180 through the end of each recording. These runs do not validate phase splits or game scoring.

**2025 Manta Sim.** The scorer rejected both corner fits because too few tags were detected and no reference image was available. Main-only tracking scored 61.47%. The simulator marks a robot visible when its centre projects inside a camera panel, even behind an obstruction. All six robots therefore count throughout this match. Keep this result separate from hand-labelled broadcast accuracy and visibility-filtered simulations. The next useful test is to retain the simulator's verified camera poses and measure coverage against actual rendered visibility.

## 2026 paired controls

The 2026 comparisons ran before the field-boundary correction. The two broadcasts and one simulated match took 52 minutes with detector tracking and 77 minutes with selective SAM 3. Both runs included the whole-match solve. The detector saved 33% of elapsed time and 66% of the tracking stage. These are single sequential runs on one machine.

| Match | Samples | SAM 3 correct | Detector correct | Wrong team, SAM / detector | Seconds, SAM / detector |
|---|---:|---:|---:|---:|---:|
| San Diego QM14 | 3,336 | 99.64% | 99.67% | 0 / 0 | 1,430 / 988 |
| Curie QM8 | 3,085 | 90.37% | 89.43% | 24 / 57 | 1,724 / 1,090 |
| Woven QM109 simulation | 3,839 | 80.02% | 80.46% | 114 / 81 | 1,494 / 1,040 |
| Pooled | 10,260 | 89.51% | 89.41% | 138 / 138 | 4,648 / 3,119 |

SAM 3 scored 9,184 correct positions and the detector scored 9,173. At a stricter 0.5 m both scored 8,225. The identical total of wrong names hides a reversal between Curie and the simulation. Adjacent samples are correlated, and these three recordings cannot establish equivalence across events.

## Measurement

- Local changes based on `fb85ce493`. One rented RTX 4090 ran one view at a time at 10 fps with corner stride 2 and 200-frame SAM chunks. We used the same detector weights, S4 appearance model, local Gemma judge and S1 window reader throughout. The scorer started fresh for each run. Cross-match gallery, event lineup, hard-negative mining, announcements, robot height and deferred HUD rendering were off.
- The detector jobs logged zero SAM frames. The paired jobs differed only in `tracking_backend`. We checked source fingerprints, rosters, camera versions, orientations, ranges, frame grids, the actual tracker, final reader errors and the saved whole-match result. Time includes final labels and the extra solve.
- [The evaluator](../web/field/gt_scoring.py) pairs positions one-to-one within 1 m before checking the team. Correct counts include short interpolated gaps unless marked measured only. A position outside the radius counts as a miss. Dense broadcast labels are sampled every 0.25 s over visible, processed positions. Woven QM109 uses a two-numbered-face stress configuration and requires at least 50% visibility in one camera.
