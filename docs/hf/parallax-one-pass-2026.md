---
license: agpl-3.0
library_name: pytorch
pipeline_tag: object-detection
tags:
- frc
- first-robotics
- yolo
- yolo26
- video-understanding
- parallax
---

# Parallax one-pass engine (FRC 2026)

The small networks behind Parallax's one-pass engine. It decodes a match broadcast once and gets every robot's box, bumper number,
path, heading and shots from that single pass, over the main view and both corner cameras.

| File | What it does | Size |
|---|---|---|
| `detector.pt` | Finds robots and bumpers in every view. YOLO26s, one network in place of three large ones. Classes: `fuel_ball`, `robot`, `hub_opening`, `blue_bumper`, `red_bumper` | 20 MB |
| `shots.pt` | How many balls each robot sends at its hub, or elsewhere, in every tenth of a second. Judges all six robots together | 3 MB |
| `heading.pt` | Which way a robot faces, from one crop | 12 MB |

The engine also uses the [team number reader](https://huggingface.co/TeamParadox/parallax-team-number-reader) and the
[robot embedder](https://huggingface.co/TeamParadox/parallax-robot-embedder).

## Results

**Whole engine**, on broadcasts with hand-tracked robots:

- Nine broadcasts that nothing was tuned on: 1,250 of 1,293 positions right within 1 m, 14 with a wrong team.
- 91 to 102 s for a three-camera match on an RTX 3090, including shots and headings.

**Shots**

- Hand-labelled firing seconds in two matches (2026cur QM22 and QM84): F1 0.80, precision 0.71, recall 0.92. The design was
  chosen with these two matches in view, so treat this as a development score.
- 27 bursts from held-out matches, counted by two independent AI reviewers: 130 balls estimated, 132.5 counted.
- Robots blacked out on purpose in held-out matches: 1,298 of 1,452 labelled shots still found.
- Three simulated matches with exact truth, whole engine: 2,046 shots estimated, 2,131 fired.

**Heading**, on 12 teams never trained on: chassis axis within 15 degrees on 97.4% of crops, the true front within 30 degrees on
86.5%. The front and back of a robot are sometimes confused.

## Limits

- 2026 game only. Robots are found in other seasons, but shots mean fuel at a 2026 hub.
- The very fastest bursts read low, about 13 balls a second where labels say 16.
- Shots while a robot is hidden are estimates.

## Use

`detector.pt` is a normal Ultralytics checkpoint:

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

model = YOLO(hf_hub_download("TeamParadox/parallax-one-pass-2026", "detector.pt"))
found = model(panel, imgsz=960, conf=0.2)
```

`shots.pt` and `heading.pt` are PyTorch checkpoints for two networks of the one-pass engine (`TeamShotNet` and `HeadingNet`). That
code is not public yet. It will come to the [Parallax repository](https://github.com/Paradox2102/frc-vision-scorer).

## Training data and credit

These models build on the work of **Jonathan Norris** and [FRC Vision Scout](https://frcscout.app), used with his permission:

- `heading.pt` learned from his public robot-angle set (186,569 crops).
- `shots.pt` learned from the launches in his public match exports (108 matches) and from 34 of his simulated matches.
- `detector.pt` learned from the [det_v5 dataset](https://huggingface.co/datasets/TeamParadox/parallax-det-v5) and 9,026 panels from
  seven events, labelled by our larger models together with his boxes. Some of those larger models saw frames of a simulation
  provided by FRC team 3128.

The networks and training are ours. The idea of small dedicated models for this task came from his project.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision scouting system.
License: AGPL-3.0 (Ultralytics).
