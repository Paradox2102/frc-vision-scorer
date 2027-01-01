# Robots no detector sees, in the one-pass pipeline

On by default. `ONEPASS_CARPET=0` turns it off. Code: [`carpet.py`](../web/field/onepass/carpet.py), tests: `tests/test_onepass_carpet.py`.

The main camera does not move, so for every 15 cm of carpet it is known in advance which pixels a robot there would cover and whether a hub or reef hides
it. After the paths are solved, this step looks at the moments a robot has no measured place and uses what the picture says about the carpet.

The field map and the idea of letting empty carpet count come from [Parallax RT](https://github.com/JacobS012/frc-vision-scorer) by JacobS012 (AGPL-3.0),
`web/realtime/fieldmap.py`.

## How it works

1. **Empty carpet.** A place is empty when the picture there equals the field without robots: the median over the match, with every robot box cut out. People
   in front and dark bumpers therefore do not count as empty. The strip where the bumper would touch the carpet is checked as well, because a robot also
   changes the picture of the carpet up to a metre in front of it.
2. **Corner places over empty carpet are dropped.** A corner camera alone can be 1 to 2 m off. If the main camera sees bare carpet there, the place goes.
   It stays a weak hint, because the robot is often just behind the hub beside it.
3. **Gaps.** Between two sightings, the cheapest path that a robot can drive, off empty carpet, outside hubs and reefs and away from other robots.
4. **What the camera cannot see is not empty.** Places below the lowest point any robot box reached in that part of the picture are left out. At
   2026capoh a wall in the foreground hides the near side, and a wall never changes.

Places the main camera measured are never touched. The new places have the source `motion_estimate`, so no shots are credited from them.

## Results

1 January 2027, all 13 labelled broadcasts, within 1 m. 2026cur QM8 and 2025hop QM2 were used for tuning, and 2026capoh QM31 to find the two flaws that
the hint and the fourth rule mend. The other ten were only scored, but twice: before and after that repair.

| | Right | Wrong team | Missed |
|---|---:|---:|---:|
| Ten held-out matches, before | 7,880 | 22 | 98 |
| Ten held-out matches, gaps filled without looking at the picture | 7,889 | 24 | 87 |
| **Ten held-out matches, this step** | **7,907** | **21** | **72** |
| All 13, before | 13,541 | 70 | 499 |
| **All 13, this step** | **13,674** | **72** | **364** |
| All 13, Parallax RT on the same cameras | 13,625 | 106 | 313 |

- Nearly all of the held-out gain is in 2026hop QM45 and 2026casnd QM14. The other eight have few labels, and five of those have no corner cameras.
- Places the labellers estimated while a robot was out of view (four matches, 2,253 moments): 1,652 within 1 m, before 1,453. Filling gaps without looking
  gives 1,665, so this gain comes from always giving a place, not from the evidence. The labels are guesses themselves.
- Time: 1.4 s a match. The whole job took 88.5 s with it and 87.3 s without (2026cur QM8, RTX 3090, nothing else running). Points per robot were identical.

## Bumpers that are not blue

4322 wears teal. Three matches with it on the blue alliance, at events the detector was never trained on, were run with the shipped settings. An assistant
named the robots on numbered pictures before any tracking (`scripts/onepass/season_test.py`).

| | Right | Wrong team | Missed |
|---|---:|---:|---:|
| 4322 in 2026caoec QM8, 2026gal QM13 and 2026calas QM29 | 44 | 0 | 1 |
| Its six blue partners, in royal blue or nearly black | 71 | 0 | 0 |

Its bumper was taken for blue at 97, 73 and 94% of its main-view places and for red at 0 to 2%. Galileo is the dark one: the rest there had no colour, which
does not count against a name. 4322 is not new to the detector: about 600 training pictures come from its matches at two other events.

## Tried

- **Bumper colour as evidence**, not in the code. It shows the right alliance at 74 to 95% of measured robots and the wrong one at 0 to 3%. In gaps it is a
  tie: 7,911 right and 20 wrong on the ten matches, against 7,907 and 21, but 992 against 1,009 hidden moments within 1 m.
  Colour at places where it was seldom a robot had to be ignored, or a blue spot near the 2025 coral station drew a hidden robot away.
- **Colour to correct measured places.** Worse. Where the two differ by more than 0.7 m, colour was more than 1 m off in 227 of 287 cases, ours in 10. It is
  usually another robot.
- **A hint along the ray of the corner camera.** No gain over a plain hint.

## Open

- About half of the places still more than 1 m off on 2026cur QM8 are measured ones, often near the wall, where the foot of the robot is hidden.
- Only the main camera is searched. The corner views could be looked at the same way.
