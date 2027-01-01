# Foul calls in the one-pass engine

When a referee gives an alliance points for a foul, the engine says when, how many, to whom and, where it can, what probably caused it. The calls need no
model. It works on 2026 broadcasts that show the ball counter beside the total score.

1. **Read the calls off the scoreboard** (`Scoreboard.gaps`, `fouls.rises`). Total score minus balls leaves fouls and climbs. Both numbers are read from the same
   picture twice a second. A change counts when it is a multiple of five and four readings in a row agree. A fall is a call that the referee took back.
2. **Take out climbs in auto.** They show as 15 points, like a major foul. The official result settles it when it is out. Until then a rise is a climb only
   if a robot stood at its own tower as auto ended, because hardly any robot climbs. End-game climbs never showed on the picture: 0 of 13 alliances at Curie.
3. **Look for the cause in the paths** (`fouls.cause`). Two rules, both major fouls:
   - G420: a robot within 1.25 m of an opponent that is at its own tower in the last 30 seconds, up to 20 seconds before the call. Nobody has to be climbing.
   - G403: a robot with its bumpers all the way over the centre line in auto, up to 22 seconds before the call.
4. **Add what the officials showed** ([referees](one-pass-referees.md)): a signal right before the points, signals without points, and counted pins, which are the cause (G418) of
   a call right after them.
5. **Add the station light** ([lights](one-pass-lights.md)) of a robot that is blamed, if it showed a lost connection or an emergency stop at that moment.
6. **Compare with the official result** from The Blue Alliance, if it can be reached. Referees change calls after the match, so the two can differ.
7. **Turn it into steps for the picture** (`fouls.steps`): counting, warning, penalty, each with the alliance, the robots and a short text.

The result is `fouls.json` in the replay folder. `/layers/<replay>/` shows it as a list, as flags in the timeline and as a ring on the carpet:

| State | Ring | When |
|---|---|---|
| Counting | Fills up over three seconds, with the seconds above it | A referee counts a pin |
| Warning | Dashed | The count ended and no points followed |
| Penalty | In the colour of the alliance that fouled | Points for a foul, or a signal that only the official result explains |

The ring goes with the two robots while they are together and stays where that was when they drive apart. Without a likely cause there is no ring, only a label under the scoreboard.

`python -m scripts.onepass.foul_calls REPLAY_ID` adds it to finished replays without a graphics card.

## How good is it?

Measured on stored paths of two whole events (31 December 2026). The limits were chosen on Curie. The size of the tower area was then widened after
looking at both events, so the last SoCal numbers are not a blind test.

| | Curie, 136 matches | SoCal championship, 131 matches |
|---|---|---|
| Alliances whose last reading equals the official foul and auto climb points | 244 of 270 | 231 of 260 |
| Calls | 207 | 211 |
| of them with 15 points or more | 84 | 75 |
| G420 named, last 30 seconds | 15 of 31 | 12 of 30 |
| the same, with the paths of other matches | 3.0 | 3.2 |
| G403 named | 7 | 6 |
| the same, with the paths of other matches | 2.0 | 1.2 |

So about three of four named causes should be real, and **about nine of ten calls keep no cause**. At Curie seven alliances that differed from the official
result were looked at by eye: every number had been read correctly, the referees had changed the calls.

Checked in the video: the last call of 2026cur qualification 84. 7539 pushes 125 against its tower with ten seconds left and the 15 points appear four seconds later.

## What did not work

- **Naming robots that touch right before a signal.** Within 4 to 1 seconds before 40 seen signals an opponent was touched in 28% of the cases, at other times of the same
  matches in 34%. Before all 373 timed calls it was 35% against 40%. So contact alone names nobody.

- **Pins (G418) from positions.** Two robots close together, one of them hardly moving, for three or five seconds: 18 settings, none better than the paths
  of another match. Contact is too common. Only a referee's count tells, so a pin is named when one is seen.
- **Shooting from outside the zone (G407).** No connection with the calls.

Not seen at all: fouls by people, balls thrown out, catching, extension, damage. A warning or a count that ends without a foul leaves no trace on the scoreboard,
so it is only known when a camera shows the official.
An entry shows some 3 to 17 seconds after the act, so the time of a call without a cause is late by that much.
