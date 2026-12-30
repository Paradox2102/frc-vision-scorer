# One-pass Parallax: small models, no live loop

30 December 2026 · [Engine](../web/field/onepass/engine.py) · [Benchmark](../scripts/onepass/bench.py) · [Student training](../scripts/onepass/train_student.sh) · [Speed study](vision-scout-speed-2026-12-30.md) · [Scout replication study](vision-scout-replication-2026-12-30.md)

**Replace the live scoring loop with one pass over the video, then shrink the models inside it.** FRC Vision Scout is fast because it decodes once and batches small networks. Its models alone would not fix Parallax: the detector's forward pass was 13.6% of our wall time in [R5](detector-precision-2026-12-29.md).

**Where it stands.** The prototype follows and names all six robots in **27 seconds per three-camera match and 19 seconds per single-camera match on a local RTX 3090**, at the accuracy of today's full job. It runs as a normal scorer job with `tracking_backend: onepass`, reads the scoreboard, credits shots and writes a replay. A full San Diego QM14 job took about a minute. Floor-fuel density is not in it yet, and the full replay with shot credit has not been reviewed.

| Prototype version | Three-camera match | Hand-tracked, 1 m | Other events | New England |
|---|---:|---:|---:|---:|
| Three large detectors, stages in sequence | 78 s, shared card | 12,284 / 67 | 222 / 12 | 1,016 / 10 |
| One small detector, deinterlaced input | 43 s | 12,293 / 51 | 221 / 11 | 1,015 / 13 |
| Same, stages overlapped | **27 s** | 12,295 / 50 | 221 / 11 | 1,016 / 10 |
| Same, detector round 2 | same network size | 12,288 / 55 | **228 / 10** | **1,022 / 4** |
| Reference: earlier Parallax results | 549 s, full job, RTX 5090 | 12,321 / 88 | 213 / 13 | 958 / 27 |

Accuracy cells are correct / wrong out of 12,817, 264 and 1,029 samples. See [below](#what-we-measured-today) for where each reference comes from. At 0.5 m the current version scores 10,844 / 29 against 10,869 / 65.

## What made the difference

- **One small detector instead of three large ones.** YOLO26-S, 10M parameters, trained for 67 minutes on a rented RTX 4090 from our public dataset. It replaces YOLO26-L, RT-DETR-L and a separate bumper model, about 84M parameters together.
- **It must see a deinterlaced picture.** Broadcast frames weave two moments together. Feeding the small detector single fields on the main and corner views raised correct positions from 12,111 to 12,293. Deinterlacing the corners alone gave 12,150.
- **Overlap the stages.** Decode, detection and evidence run on separate threads with bounded queues. Direct network calls and GPU normalization replaced framework wrappers. On San Diego QM14 the overlapped version found the same 11,292 robot boxes and named 6,673 bumpers against 6,676, with an identical score.
- **Keep appearance at 10 Hz.** Halving it cut New England from 1,015 to 991 correct and raised wrong names from 13 to 31. Borrowing the vector of the overlapping box one tick away recovers most of that and stays available as an option.
- **Full-resolution input did not help.** The small detector trained at half scale scored 3,232 instead of 3,324 on Hopper at 1920 pixels.

## What we measured today

**The live loop and Gemma do not help the final paths.** I took the frozen solver inputs for the four hand-tracked matches and removed every name that came from the live tracker, window labels or Gemma. Only S1 digit reads and S4 appearance remained, with the appearance gallery seeded from exact reads on the first solve.

| Names given to the solver | Correct at 1 m | Wrong | Missed | Correct at 0.5 m | Wrong at 0.5 m |
|---|---:|---:|---:|---:|---:|
| Today: live tracker, window labels and Gemma | 12,321 | 88 | 408 | 10,869 | 65 |
| S1 digits only | 12,132 | 205 | 480 | 10,686 | 158 |
| S1 digits, then S4 seeded from them | **12,375** | **53** | 389 | **10,933** | **21** |

**The first prototype dropped the tracker as well.** It decodes at 10 Hz, runs the existing detectors, S1 and S4 in batches of eight frames, and calls the existing solver. The three matched broadcasts from the speed study:

| System | Hardware | Seconds, three matches | Correct / wrong at 1 m | Correct / wrong at 0.5 m |
|---|---|---:|---:|---:|
| Parallax today | RTX 5090 | 1,537–1,646 | 9,446 / 77 | 8,220 / 50 |
| FRC Vision Scout | RTX 5090 | 369 | 8,695 / 3 | 7,150 / 2 |
| One-pass prototype | RTX 3090, shared with a desktop and a second run | 242 | 9,418 / 48 | 8,259 / 29 |

The prototype covers robot paths and names only. It leaves out the scoreboard, fuel, shot credit, camera checks and replay video, all of which the other two rows include. Compare its accuracy directly. Treat its time as the budget already spent, not as a finished job.

**It holds up on matches it was never tuned on.** The four hand-tracked matches have been tuned against for weeks, so nine other labelled broadcasts decide what ships. Correct and wrong are within 1 m unless noted.

| Labelled set | Samples | Prototype correct / wrong | Best earlier Parallax result, correct / wrong |
|---|---:|---:|---:|
| Four hand-tracked matches | 12,817 | 12,284 / 67 | 12,321 / 88 |
| Same, within 0.5 m | 12,817 | **10,930 / 37** | 10,869 / 65 |
| Four broadcasts from other events | 264 | **222 / 12** | 213 / 13 |
| Five New England championship matches | 1,029 | **1,016 / 10** | 958 / 27 |

Reference rows come from [frozen solver inputs](crossing-recovery-2026-12-29.md), the archived December 20 whole-match paths and the [bumper gallery trial](bumper-gallery-2026-12-30.md). They used older settings, so treat small differences as ties. The prototype figures include the scorer's learned gap filling and path refinement.

**Corner bumpers matter. The corner robot detector does not.** Reading bumpers in the corner views adds 519 correct positions on the hand-tracked matches and 35 of 264 on the other events. RT-DETR robot boxes in the corners take about 70 seconds per match and change the correct count by −26 to +23, depending on the confidence cut. The prototype leaves them out.

## Where the time goes

Seconds per match. Today's column averages the three reference runs on RTX 5090s. The prototype column averages four matches on the shared RTX 3090. The last column is a target, not a measurement.

| Stage | Today | Prototype | Target | What gets it there |
|---|---:|---:|---:|---|
| Clock scan and corner checks | 21 | not included | 5 | Fit cameras once per event, verify on a few frames, run beside detection |
| Frame export to JPEG | 32 | 0 | 0 | Frames stay in memory |
| Detection and tracking | 121 | 41 | 10 | One compact detector for all views, robots and bumpers together |
| Scoring loop | 266 | 0 | 15 | Fuel from the same frames, [CUDA flight fitting](fuel-speed-2026-12-30.md) |
| ID review, reads and appearance | 83 | 19 | 6 | No Gemma. Batched S1 and a smaller appearance model |
| Solve | 1 | 2 | 2 | Two passes |
| Everything else | 25 | 15 | 6 | Crops and resizing on worker threads |
| **Total** | **549** | **78** | **about 45** | Roughly 12 times faster than today on one match |

A queue should do better than the single-match figure, because the next match's detection can overlap this match's solve.

**Most remaining errors are missed detections.** The prototype still gets 533 of 12,817 hand-tracked samples wrong at 1 m.

| What the prototype had to work with | Errors | Share |
|---|---:|---:|
| Nothing within 1 m from any detector | 333 | 62% |
| Only a corner robot box, which it ignores for speed | 84 | 16% |
| A bumper but no robot box | 48 | 9% |
| A main-view robot box | 68 | 13% |

A better detector can address about three quarters of what is left. Appearance and association can address the rest. That sets the order of the work below.

## His match exports are the best labels we have

Jonathan has given us permission to train on his data. Beyond the four training sets, his site publishes 13,376 processed matches from 164 event codes. Each export holds, at 30 frames per second, a pixel box for every robot he detected, its team with a confidence grade, its field position and its heading, plus every launch with the robot he credits. Each one names its YouTube recording.

We already hold the matching video for 265 of those matches. A spot check on Curie QM84 and Southern California QM20 lined up exactly, two of our frames to one of his. That gives labels for robots, appearance, orientation and shot credit without any hand work. His software made them, so they can teach a model but cannot judge one. Our 13 labelled broadcasts stay out of every harvest.

YouTube refuses downloads from rented machines, so new footage has to come through the home connection.

## The work, in order

### 1. Ship the one-pass engine

This is most of the speedup and needs no new model.

- Add it as a selectable engine that writes the same replay format, so the Web UI, scouting exports and overlays keep working. The current engine stays available until the new one wins on every check.
- Read the scoreboard and clock from the same decoded frames.
- Take fuel from the same pass. Look at full frame rate only near hubs and shooters. Fit flights with the CUDA solver, which cut fitting from 137.5 to 1.84 s across five simulations with identical flights.
- Render the HUD video on request instead of inside the job.
- The live preview goes away for this engine. Results arrive in about the time the preview used to take to warm up.

### 2. One detector for every view

*Item 4 on the wish list.*

Round two is in the engine. It added seven events across 2025 and 2026 and improved every measure on the nine broadcasts nobody tuned on: 1,250 of 1,293 correct against 1,237, and 14 wrong names against 21. The four tuned matches stayed level. Round three goes after the robots still missed.

| Round | Data | Purpose |
|---|---|---|
| 1, done | Our public det_v5 set, 9,369 images | One small network matches the three large ones |
| 2, done | 9,026 checked panels from seven events across 2025 and 2026, labelled by our three large models and his boxes together | New fields, layouts and bumper styles |
| 3 | Frames where the solver knows a robot is present and the detector missed it | Our own hard cases, which nobody else has |

Round three is how we improve on his recipe. His labels come from agents looking at pictures. Ours can come from the whole-match solution, which knows where a robot was before and after the miss. Add a bumper-centre keypoint from simulation, then compile with TensorRT.

### 3. Whole-robot appearance across seasons

*Item 1.*

S4 trained on crops from 13 events. The local harvest holds 53,501 robot crops with a usable team label from 203 matches across 2024, 2025 and 2026. Jonathan's matcher set adds 83,031 crops of 497 teams, each with a digits-hidden copy. After dropping reserved events, round one trains on 195,301 images.

- Train S5 on both, with digits often hidden so it has to learn the robot.
- Treat a team as one robot for the whole season. S4 treated the same robot at two events as two different robots, which would teach it the wrong thing once events overlap.
- Draw negatives from the same alliance in the same match. Colour settles the rest, so those are the confusions that cost us.
- Pair main and corner views of the same robot at the same instant.
- Add the matches already in our replay database, using only stretches confirmed by exact digit reads.
- Score it his way as well as ours: pick one of three alliance partners, digits hidden, teams never seen in training. He reports 97.9% per tracked robot in Ontario. We have no equivalent number for S4 yet, so measure that first.

### 4. Learned association inside the solver

*Item 2.*

The solver links detections with a hand-written distance and time cost. Today's [separate linker](robot-motion-2026-12-30.md) made 60 mistakes where saved names made five, so a network should not make the decision alone. Put it inside the solver as the link cost, where digits, appearance and the one-robot-per-team rule can still overrule it.

Train on 41 simulated matches with exact identities, plus real stretches with an exact digit read at both ends. Saved perception makes each experiment a CPU replay of a few seconds per match instead of a full GPU job.

### 5. Orientation

*Item 3.*

The first version trained in eight minutes on Jonathan's 186,569 angle-labelled crops. On 12 teams it never saw it finds the chassis axis within 15° on 97.4% of crops and the true front within 30° on 86.5%. Those labels come from his software, so check it against our reviewed Curie turns before use. Next, connect it to the solved paths. Predict the angle relative to the camera ray, then smooth over time without assuming a robot faces the way it drives, because swerve robots don't. Report the square axis and the true front separately. Feed the turn rate to association and the front to shot credit.

### 6. Fuel credit

*Not on the wish list, and the one place Scout is clearly ahead.*

A first shot network runs inside the one-pass engine and fills the usual shot credit, volleys and scouting fields. It trained on Jonathan's launch labels for 108 matches and agrees with them at 0.868 F1 on 11 held-out matches. **On our own hand labels it scores 0.670, no better than production.**

| Which robot fired in this second? | QM22 | QM84 | Both |
|---|---:|---:|---:|
| Parallax production | 0.630 | 0.716 | 0.682 |
| ActivityNet, retrained | 0.737 | 0.735 | 0.736 |
| One-pass shot network, main camera only | 0.738 | 0.620 | 0.670 |
| FRC Vision Scout | 0.808 | 0.806 | 0.807 |

Of the firing seconds the main-camera version missed, 88% on QM22 and 72% on QM84 had the robot in the main view for less than a third of the second. Robots shoot next to the hub, where the main camera often loses them and the corner cameras look straight at them.

**The second version looks at all three cameras.** It adds corner views of 114 real matches and 34 simulated ones, where every ball's shooter and outcome is known even when the main camera sees nothing. The main view is blacked out at random in training.

| Held-out matches, F1 per robot-second | Main camera only | All cameras |
|---|---:|---:|
| 11 real, against the public labels | 0.766 | 0.811 |
| Same, robot hidden from the main camera | 0.125 | 0.517 |
| 3 simulated | 0.896 | 0.975 |

On our hand labels it scores 0.694 on QM22, 0.723 on QM84 and **0.711** on both, at the cut-off fixed in advance. That passes production, not Scout. Recall is 0.82 and precision 0.63. Of 198 false alarms, 87 are the second next to a real burst.

**The hand labels miss some hidden shooters.** Team 125 fires from about 13 to 16.5 s in QM22, plain in the right corner camera and unlabelled. The labels stay as they are. A [blind review](../scripts/onepass/shots_audit.py) of every second on which labels and models disagree is being prepared, with agreed seconds mixed in as controls. Until it is done, read these scores with care. Hand-label about ten more matches before trusting a ranking.

Next: judge made or missed from the main camera.

### 7. Prove it on 2025

The methods have to work on a game nobody has labelled for us. REEFSCAPE is the rehearsal: the same robots' job of driving and carrying numbers, but another field, other AprilTags, two game pieces and scoring by level.

**What depends on Jonathan's data today**

| Part | Trained on his labels? |
|---|---|
| Robot detector in the engine, number reader, appearance model, path solver | No |
| Detector round 2, now the engine's detector | His boxes are one of three votes on two of its seven added events |
| Orientation, not connected yet | Entirely |
| Shot network | Entirely |

**Rules for the test**

1. None of his labels, weights or exports.
2. Start from a detector that never saw a 2025 picture. The current training set contains some, so this needs its own training run. The number reader and appearance model trained partly on 2025 events, so report them separately.
3. Split by event. Adapt on Canadian Pacific and Central Valley, then test on Hopper, Hueneme and Galileo.
4. Measure after 0, 1, 5 and 20 matches of new footage, labelled only by our own large models. That curve is what a team will live through after kickoff.

**What we already have.** 422 local 2025 broadcasts from five events, the 2025 tag layouts and field model, calibrations for Hopper, one hand-tracked match, and The Blue Alliance's official record of which branch was filled in 1,986 of 1,992 checked alliance-matches. The current engine already gets 2,861 of 2,960 positions right on Hopper QM2 in 28 seconds. That match has been tuned on, so it is encouraging, not proof.

**First result, 30 December.** Two matches each at Hueneme and Galileo, 376 marks on robots named by eye before any tracker ran. The names come from AI reviewers and were spot-checked, so they do not replace hand labels.

| Correct / marks (wrong names) | Never saw 2025 | Current detector, trained on both events |
|---|---:|---:|
| Galileo | 185 / 192 (2) | 186 / 192 (2) |
| Hueneme | 146 / 184 (4) | 165 / 184 (4) |
| Total | **331 / 376 (6), 88.0%** | 351 / 376 (6), 93.4% |
| Clearly visible robots | 208 / 215 (0) | 214 / 215 (1) |

The training set needed more than a filter on file names: an undated group held 2025 broadcasts, some from Hopper. [only_2026](../scripts/onepass/only_2026.py) keeps a picture only with evidence that it shows 2026. The number reader and appearance model did see other 2025 events, so this tests detection and calibration, not the whole system. Most marks sit under a detector's box and use the same calibration, so they test names and presence more than exact position.

**Calibration without hand-placed points.** [Tag matching](../scripts/onepass/few_tags.py) predicts where unreadable tags should be and looks for their known pattern. All four test matches have three calibrated cameras. Hopper's right corner still fails, with two usable tags. The first version compared tags with their mirror image and could not tell one tag from another. The scores above used it. Solving again with the fix moved the main cameras by about 1 cm and the corners by at most 7 cm (medians), so they stand. The comparison on 2026 matches has no result yet.

| Milestone | Pass mark, fixed in advance | Judged by |
|---|---|---|
| Calibrate new events from the 2025 field and tags | No hand-placed points | Tag alignment, spot checks |
| Follow and name robots | Within one point of the 2026 result on unseen events | New hand labels from two events |
| Find every CORAL and ALGAE score with its time and level | Agrees with the official end state | The Blue Alliance |
| Credit the right robot | At least as good as the nearest-robot rule, then better | About five hand-labelled matches |

**Learning to score without anyone's labels.** Every FRC broadcast shows the score. When it jumps, some robot on that alliance just scored, and the solved paths say who was in position. A network can learn from thousands of those moments, using the official totals as a hard constraint. In 2025 scorekeepers enter pieces by hand, so the jump comes late and the timing has to be learned loosely. Try this on 2026 first, where the hub counts automatically, and compare it with the network trained on Jonathan's labels. If it holds up, it is the method for 2027.

## How a change gets accepted

- **Thirteen labelled broadcasts in three independent sets**: four hand-tracked, four from unseen events and five from the New England championship. The first four have been tuned against for weeks. A change must hold on the other nine.
- Correct positions may not fall and wrong names may not rise, per set, at 1 m and 0.5 m.
- Time is measured with nothing else on the card, on the same machine as the control.
- Fuel and shot credit are scored separately. Good paths say nothing about them.
- Before release, hand-label three events nobody has touched and run them once.

## Cost

A US RTX 4090 on Vast.ai lists at about $0.43 an hour today.

| Run | Estimated GPU hours | Estimated cost |
|---|---:|---:|
| Detector round 1, done | 3 | $1.30 |
| Label frames with the large models | local RTX 3090 | $0 |
| Detector rounds 2 and 3, two sizes | 30 | $13 |
| Appearance S5, six recipes and two repeats | 20 | $9 |
| Orientation and association | 6 | $3 |
| Paired speed and accuracy runs | 15 | $7 |
| **Total** | **74** | **about $33** |

These are estimates before the runs. The scorer's system drive has about 13 GB free. The project drive has over 200 GB.
