# Coral and algae in the one-pass engine (2025)

Goal: one pass over a REEFSCAPE broadcast gives every coral scored (branch, level, time, robot), algae from pickup to
processor or barge, algae thrown by human players, and coral on the floor. Robots, numbers, paths and headings already work.

## What we start from (surveyed 30 December 2026)

- No hand labels, no timed events and no trained weights for coral or algae exist. Today's scripts use colour rules, need the
  official result to time a coral, and take 160 to 220 s per match on top of robot tracking.
- 513 matches have video and an official breakdown (gal 140, bcvi 96, caph 91, casd 90, cafr 65, hop 30, cur 1): each reef
  branch at the end of auto and of the match, trough, processor and net counts. No times and no scorers.
- Every event shows a main view and one close view per reef. The graphics count each alliance's algae, and in playoffs its corals.
- Partner simulation (team 3128) has exact boxes and events. It is private: train on it, never commit or share it.
- Main-view and reef-view faces: 8 of 12 are seen from the front, 48 of 72 branch places. The rest are seen through the reef.

## Labels nobody has to draw

- A branch empty at the end was empty throughout. A branch filled in auto is filled from then on. Both hold for every moment,
  so the official results label most of the match. Only the moment of filling is unknown, and the network finds it.
- The algae count on screen holds every scored algae, net and processor together (119 of 122 alliances equal the official sum). The
  score step at the same moment gives the place: 4 points net, 6 processor. The processor has a sensor, so its steps are facts.
- Corals are entered by a scorekeeper: 0.9 s late in the middle, 3 to 20 s late for one in four, another level for one in 20
  (570 corals timed by the reef cameras). The cameras decide corals. The scoreboard only hints. The official end state comes from the
  same people, so a disagreement is looked at before it counts as the network's mistake.
- Score jumps have few possible causes (coral 2 to 5 in teleop, 3 to 7 in auto, processor 6, net 4) and bound the rest.

## Parts

| Part | How | Trained on | Checked against |
|---|---|---|---|
| Cameras | tag matching per event, the reef's own tags in the close views | - | tags left out, reef drawn on the picture |
| Reef branches | a small network looks at every branch place in every view, ten times a second, with robots' positions | official end states | matches and events held out |
| Time of each coral | the change that explains the whole match best, without the official result | - | simulation, and blind checks of real moments |
| Coral and algae boxes | two more classes in the unified detector | simulation, real pictures labelled offline by a large model | hand-checked pictures from unseen events |
| Floor coral | boxes on the carpet, followed over time | - | hand-checked moments |
| Algae journeys | boxes joined to robots, processor, net or a person behind the wall | - | processor count on screen, official net count |
| Who scored | today's joint search (`reef_attribution.py`), fed with solved paths | - | simulation, blind checks |
| Climbs | robot paths at the cages plus the extra camera of the last 20 s, see below | official climbs against robots nowhere near a cage | official results, blind checks of the disputed ones |
| Trough (L1) | last: hidden faces and piles make it the hardest | official counts | official counts |

## Climbs

The official result says deep, shallow, parked or none. It cannot say why a robot only parked. In six events 1,334 robots of 3,918
climbed, 1,884 parked and 700 did neither. For those 2,584 we want one of four answers:

- **Tried and failed**: the robot touched a cage and worked on it (the cage tips, or the robot lifts and drops).
- **Ran out of time**: lined up with a cage or on its way into one at the buzzer, without having touched it. Team rule: never
  count this as a failed try.
- **Parked on purpose**: under the barge at the buzzer, never working on a cage.
- **Never tried**: elsewhere, with where it was and what it did instead (still scoring, defending, dead).

The 1,334 official climbs show what an attempt looks like from the approach to the lift, in paths and in the picture. Robots far
from the barge show what it is not. A small network learns that difference, and is then asked about the robots that parked or did
neither. The position decides which robot belongs to which cage, climbers first. `endgame_climb_2025.py` already does this by
rule for Hopper with one hand-made calibration. It stays as the yardstick. Its split between tried and parked was never checked.

The extra camera shows the same view at every event, so its lens and place can be learned once, like the reef cameras.

## Splits

Never train on San Diego (casd, reserved). Hopper, Port Hueneme and Galileo stay test events for the detector that must work in a
season it has not seen. The 2025 piece networks train on bcvi, cafr and the Galileo matches not used for tests, and are judged on casd and hop.

## Bar

Better than today's scripts on the same matches, without looking at the official result, in at most 30 s more per match.

## Results (31 December 2026)

Everything comes from one decode of the recording. A match takes 39 to 43 s on an RTX 3090, after 30 to 50 s of preparation (clock, line-up,
six cameras). The final test used six matches from Hopper, Fresno and Galileo that nobody looked at before the answers were locked. The
reviewers were two language models judging picture sheets on their own, not people. Results count where both agree.

| What | Test | Result |
|---|---|---|
| Corals on the branches at the end | final test, official end state | 270 of 270, 3 extra |
| Who scored a coral | 52 corals of four other matches, bumpers read by the reviewers | 49 of 49 |
| Who scored an algae | final test, 79 algae | 61 right, 2 wrong, 9 left open, of 72 |
| Pieces on the ground | final test, 48 pieces | 35 real, 8 not a loose piece, 5 unclear |
| Who took it | the real ones, against the careful reviewer | 30 right, 4 wrong, of 34 |
| Trough corals | final test, official count (both from a scorekeeper) | 34 of 39, names not checked |
| Tried to climb and failed | 80 robots, also used to shape the rules | right 14 times in 17, but 30 of 44 tries not seen |

Known limits:

- Ground pieces: places that are no loose piece are a coral on a branch, the foot of the barge, a ball inside a robot or processor, a hat.
- Climbs: blue robots hide their own cages from the climb camera, and the banner hides the nearest red cage. The two reviewers agreed on
  70% of the robots only. "No try seen" does not mean parked on purpose. A network trained on the seconds before official climbs ranked real
  tries first 72% of the time. It found 18 of 44 instead of 14, with 4 instead of 3 false ones, and was left out. Labels by people are the next step.
- Two earlier versions failed or fell short in blind tests: algae 39 right, 2 wrong, 20 open of 61, and climbs 35 right of 54.
- One set of detector weights for both seasons cost 2026 fuel (F1 0.743 to 0.672) and robots, so 2025 has its own. The 2026 engine gives
  identical results before and after this work on 2026cur QM8 and 2025hop QM2.
- A reef full of corals can look like a robot to the detector (0.93 sure at Fresno). The solver then put a robot nobody saw there: 971 in
  2025cafr QM70 "stood" in the reef for the last 16 seconds while it was climbing. `reefscape.outside` drops every sighting within 1 m of a reef's middle.
- The announcer now adds failed climbs the cameras miss ([one-pass-announcer.md](one-pass-announcer.md)). Not joined yet: the job runner and the scouting exports. 2025 has its own replay page, built by `scripts/onepass/replay_2025.py`.
