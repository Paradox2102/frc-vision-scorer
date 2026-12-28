# How Parallax works

[Back to Parallax](../README.md) · [Accuracy and limitations](../README.md#results-so-far)

### Camera calibration: AprilTags + field geometry

The broadcast cameras are the same at every event, but their angles aren't,
and they get bumped mid-event. Calibration solves each camera's position,
angle and lens distortion from the AprilTags and the known field layout. Most
tags are too small on the stream to decode, so the app finds tag-shaped
squares, asks the configured judge to confirm each tag, and uses the field map to work out
which tag it must be. It runs automatically when an event is loaded; you
review the overlay at `/calibrate` and confirm it, or correct it by hand.

The lenses are wide-angle with strong fisheye warp at the edges, so the solve
needs tags from the middle *and* the far edges of each view; otherwise the
overlay looks right in the middle and robots near the edges land in the wrong
place. Every match is checked against the calibration: if a camera moved
between matches it re-solves from that match, and if one moves *during* a
match that camera is dropped for the match rather than producing garbage
positions. The broadcast layout (where the main and corner cameras sit in the
stream) is detected too, since it varies a lot between events.

![Calibration on very different broadcasts: Curie and a 2025 corner camera on top, Hawaii and Utah below](blog/img/calibration_combined.jpg)

Field geometry also lets the tracker ignore anything outside the field
(robots in queue, the stands) and refuse to start a new robot on static
structures such as hubs and FMS radio poles.

### Detection: YOLO

- **Bumper model** (trained by us): red and blue bumpers, which also gives the
  alliance color, with hard negatives for field equipment that kept getting
  detected as robots.
- **Field model** (trained by us): robots, fuel and hub openings.
- **Stock YOLO person model**, so refs and field staff don't become robots.

On top of the models are sanity checks added one false positive at a time:
boxes that overlap a person, or that are implausibly wide for their distance
from the camera, are rejected.

### Multi-camera detection and whole-match paths

The Balanced preset samples at 10 fps. The tracker associates detections in
each view, then merges the observations in field coordinates. A live slot
can change occupants during a match. After the final bumper reads, the
[whole-match solver](whole-match-jobs.md) links detections to roster teams
across each processed range. It can recover positions that never received
a live slot. It flags short interpolated gaps as estimates.

For a video with masks, choose **Render SAM 3 overlay** on the saved replay.
The renderer prompts SAM 3 with robot boxes without rerunning scoring.
[Selective SAM tracking](SAM3.md) remains available for comparison.

### Identity: reading bumper numbers

The bumper number is the only thing that reliably tells two robots on the
same alliance apart, so everything else only supports it.

![How a track gets a team number: live reads during the match, then a hindsight relabel at the end](blog/img/diagram_identity.png)

- **Our FRC Judge** (Gemma 4 E4B with the v3 LoRA adapter) runs locally by
  default. For live bumper reads it chooses from the roster or declines to
  identify the robot. Hosted TypeSafe Jev is an opt-in alternative.
- **Our digit reader** (PARSeq, fine-tuned on about 54,000 bumper crops from 15
  events across 2024-2026). On events it never saw, it gets about 92% of
  readable bumpers right and is wrong on under 0.5%; otherwise it declines.
- **Our robot embedder** (DINOv3, fine-tuned on pairs of the same robot from
  different matches). It keeps tracks on the same robot through crossings; it
  is never allowed to name a robot by itself.

During the match, a team locks after 3 agreeing reads and unlocks after 2
contradicting ones; a confidently wrong lock is much worse than an
unconfident one. After the match, the **hindsight relabel** cuts every track
into short windows, reads digits with PARSeq, builds a "lineup card" of each
robot *from this match* out of the sure reads, and has the judge match the
remaining windows against it. Anything still unsure stays unlabelled.

Many event streams are **interlaced** (each frame is two half-frames 1/60 s
apart), which combs moving bumpers into stripes. The relabel de-interlaces
its crops first.

![Interlaced vs de-interlaced crops from the Curie stream](blog/img/deinterlace.png)

### Training our own models: teacher and students

The digit reader and embedder were trained by downloading qual videos from 15
events across 3 seasons, saving about 455,000 bumper and robot crops, having
Jev label them in bulk (about $8 total), having Claude judge a few hundred as
a gold test set, and training small fast models that are only tested on
events they never saw. Claude is a judge and teacher here; it is not part of
the runtime pipeline.

### Scouting output

Once robots have positions and team numbers, `/scouting` shows per-team auto
paths (repeated routines grouped, red-side matches rotated onto the same
side), heatmaps of where a team spends each hub shift split by driver
station, and event-wide rankings for movement, cycles, defense and getting
stuck on the bump. Everything exports as JSON.

![Auto paths for one team across 13 Curie matches](blog/img/scouting_auto_paths_cur.png)

![Event-wide rankings: defense and cycles per teleop minute](blog/img/scouting_rankings_combined.png)

## How It's Tested

[Run the reference matches](development.md) · [Find the implementation](code-map.md) · [Review earlier experiments](experiments.md)

Changes are judged against **hand-tracked ground truth**, not the pipeline's
own opinion. The annotator (`scripts/gt_annotator_server.py`) lets you follow
one robot at quarter speed with the mouse; a scorer
(`scripts/score_ground_truth.py`) compares every pipeline run to the hand
tracks every 0.25 s. Identical runs differ by a few points, so every change
runs twice on all 4 ground-truth matches and only becomes a default if it
beats that noise and no match gets worse.

![The ground truth annotator, and how changes get tested](blog/img/testing_combined.png)
