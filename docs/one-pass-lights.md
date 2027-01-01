# The driver station lights in the one-pass pipeline

Every driver station has a light under its top rail: two lamps in the alliance's colour above an amber one. `lights.py` reads them during the pass and
says when the field lost a robot.

| Light during a match | Meaning | Where that comes from |
|---|---|---|
| Alliance lamps lit | Connected and enabled | FMS whitepaper, 2026 manual |
| Alliance lamps blinking, a second lit, a second dark | Lost connection | FMS whitepaper, 2026 manual, 11 robots on video |
| Alliance lamps dark, amber lit | Emergency stop | FMS whitepaper, one case on video (2026cascmp QM63). The 2026 manual says the alliance lamps blink, but they went dark |
| Amber blinking | Stopped for the rest of autonomous | Manual only. Never seen on video, so this reading is untested |
| All dark for the whole match | Station bypassed: no robot, or one that does not take part | 2026 manual (5.9.1), three cases on video. The FMS guide still says that it flashes |

A lit light says that the robot is connected, not that it drives. 4419 stood still for nearly all of 2026cascmp QM41 and its light blinked for 37 seconds of it.

## How it works

1. **Where to look** (`places`). The lights hang at the same three places on every 2026 alliance wall, so the cameras, already checked against the
   recording (`lens_check.py`), say where they are in the picture. The station says whose light it is: the line-up of The Blue Alliance is in station
   order, in playoffs too (checked against the team signs of four playoff matches). Lights behind the ball counter are left out.
2. **Keep** (`Watch`). From each of the ten pictures a second that the engine decodes anyway, a cut of 88 by 88 grey pixels per light. About 13 MB a light.
3. **Find the lamps** (`locate`, `follow`). Two bright dots with darkness beside and between them, both lit in the same seconds. Cameras fit worst at the edges
   of the picture, so a light may be up to 30 pixels from its place. Station 2 has the match clock beside its light, so that one is only looked for where
   station 1 or 3 of the same wall says it is. Small nudges of the camera are followed.
4. **Read** (`states`). A lamp counts as lit by how much it stands out from its surroundings in the same picture. At least four turns of about a second make it
   blink. An emergency stop needs the alliance lamps to go out as the amber one comes on.
5. **Compare** (`compare`). Did the robot really stand still? "agree" if it drove for less than 15% of the time, which working robots do in 2 of 100 half
   minutes (22 matches), "against", or "open" if no camera saw it.

Reading takes 0.5 to 1 second a match after the pass. During the pass it only copies small pieces of pictures that are decoded anyway.

Results: `lights.json` in the replay folder, `summary.station_lights`, a layer on the replay page (`/layers/<replay>/`, key B), and "light" on the announcer's calls
about robots that are dead, stuck, tipped or broken. Scouting exports do not use them yet.

## Who did not play

The Blue Alliance does not tell when a robot is missing. In 2026 a team may leave it in the pit if one member of the drive team reports to the field and says so
(G208, G301), and no result shows that. `attendance.py` finds the teams without a path and gives each the strongest word there is evidence for:

| Verdict | Evidence |
|---|---|
| Missing | Its station light stayed dark for the whole match, beside one that was lit, and it stands nowhere |
| Not seen | Light out of view, no third robot of its colour ever shows, and none stands still anywhere. Most likely missing |
| Stood still | On the field but never seen driving: its light was on, or it stands in the picture without motion |
| Not identified | A third robot plays, its number was never read |

- **Counting.** Alliances in which all three play show three robots at once in 10 to 45% of the main camera's pictures. With one missing it is 0 to 0.7%.
- **The picture without motion.** The median of 24 pictures from the whole match. Everything that moved is gone, a parked robot stays, and the engine's detector looks at
  it whole and in enlarged parts. Only boxes with the alliance's bumper colour count: sponsor logos and spectators have none. In 36 matches it reported one
  robot that no path explains, 11304 in 2026cur QM106, which the detector had never found in the moving pictures. It is only made when somebody is unaccounted
  for, and then costs 2 seconds.
- **No path is not enough.** 3309 (2026cascmp QM25) and 11304 (2026cur QM106) stood under a far trench for the whole match and have no path either.
- **Dark lights.** In 271 matches from SoCal and Curie `never_lit` names three: 1160 (cascmp QM43), 2658 (cascmp QM46) and 10922 (cur QM6), all without a robot on the
  field. 9066 (cur QM8) was missing too, but the light of Blue 3 is outside Curie's cameras, so it is "not seen".

Checked with full runs: all four verdicts on 2026cur QM8 and QM106 and 2026cascmp QM43, QM25 and QM5, and nobody reported in two matches with six robots. "Not seen" is
not proven for 1138 (cascmp QM40), 11024 (cascmp QM56) and 11304 (cur QM68): their trenches are empty, but their lights are out of view.

Results: `attendance.json` in the replay folder, `summary.attendance`, and on the replay page in the table, the timeline and the list of robots that dropped out.

## Shot credit

The shot network looks at one robot and at the score of its alliance, so a dead robot beside a scoring partner gets some of the partner's balls. `credit.able` takes
out what a robot cannot have fired: everything while its light shows a lost connection or a stop, and everything of a robot that did not play. That happens before the
points are shared, so they go to whoever did fire. A light is not believed while the cameras saw the robot drive.

| Match | Robot | Shots, passes taken out | Its points | Where they went |
|---|---|---|---|---|
| 2026cascmp QM95 | 4123 | 14, 1 | 14.7 to 9.4 | 696 +3.6, 3128 +1.3, nobody +0.3 |
| 2026cascmp QM70 | 3647 | 16, 3 | 60.1 to 57.6 | 3128 +2.9, 4419 -0.4, nobody +0.1 |
| 2026cascmp QM63 | 4999 (stopped) | 8, 0 | 55.5 to 53.6 | 4414 +1.9 |
| 2026cascmp QM90 | 973 | 14, 1 | 2.5, as before | |
| 2026cascmp QM41 | 4419 | 0, 7 | 0, as before | |
| 2026cascmp QM80 | 2710 | 0, 4 | 146.2, as before | |

Matches without a loss do not change. Robots that did not play had no shots before either, so for them the rule only guards against a stray reading. What was taken out is
"impossible" in the fuel document and is named at the bottom of the replay page.

It does not help with a robot that is connected but never drives: 973 stood still for all of QM90 and keeps 7 shots and 31 passes from the time its light was on.

## What it found

38 recordings, 30 of them from SoCal and Curie, 79 lights read: 11 robots lost their connection, in 15 separate losses, and one was stopped. 13 of the losses and
the stop were checked by eye in the pictures, all real. Announcers spoke of three of the 11 as dead or disconnected.

- 2026cascmp QM95: 4123 lost it three times for 27 s each, with 4 to 6 s in between. It did not drive during any of them.
- 2026cascmp QM90: "2710 has lost comms again" comes 2.6 s after its light starts to blink. 973 was gone for 82 s in the same match and nobody said so.
- 2026cur QM11: 4256's light blinks from 79 s to the end. The announcer notices at 136 s that the robot shows no lights.

## What was learned on the way

Each of these gave a wrong reading once and has a test in `tests/field/test_onepass_lights.py` or `test_onepass_attendance.py`.

- **A light looked for on its own** settled on the match clock when the stored camera was 23 cm off. Its digits changing looked like a light going out.
- **A picture made from the whole match** shows the lower alliance lamp and the amber one as a pair after an emergency stop, which hid the stop.
- **Brightness alone** fails when a camera changes its exposure during the match (2026hop QM2).
- **A nudge of four pixels** (2026cascmp QM25, 139 s) loses the lamps.
- **Graphics and team signs** look like a pair of lamps too, at a score of up to 89. Real lights score 104 to 181. The limit is 95.
- **A camera that was swung round** (2026cur QM44) had its lights so far off that one seemed to stay dark. Anything like a lamp nearby now rules that out.
- **The last digit of the match clock** scores up to 124. It only hangs beside station 2's light, hence the closer search there. In 2026cascmp QM46 that light
  never came on, and a wider search read the clock as "connected throughout".

## Limits

- **Coverage.** The main camera of a championship or regional field shows two or three of the six lights, mostly Blue 1, Blue 2 and Red 3. The near ends of both walls
  are outside the picture. "unseen" lists the others: nothing is known about those robots.
- **Short losses.** Under about four seconds a loss cannot be told from somebody walking past.
- **When it began.** The field blinks on its own fixed beat, and the light of a lost robot joins it wherever it is. 2710 in 2026cascmp QM90 went dark for a twelfth of a second,
  was lit for another second, and only then blinked regularly. Ten pictures a second can miss such a flash, and a light that is lost while it is lit shows nothing at first. So a loss may be reported up to a second late.
- **Other lights.** 2026utwv, 2026cass and 2026cabl have a single alliance lamp per station, 2026cc has no lights. They all show as unseen. Read so far: SoCal, Curie,
  Hopper and Port Hueneme. Hawaii's picture is too pale: its team signs look more like lamps than its lamps do.
- **Other seasons.** Only 2026's places are measured (`ALONG`). The 2025 runner does not use this.
- **Dark lights** need a lit one beside them on the same wall. Red 3 is usually the only light of its wall in view, so a missing robot there is "not seen".
