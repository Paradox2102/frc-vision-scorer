# The driver station lights in the one-pass pipeline

Every driver station has a light under its top rail: two lamps in the alliance's colour above an amber one. `lights.py` reads them during the pass and
says when the field lost a robot.

| Light during a match | Meaning | Where that comes from |
|---|---|---|
| Alliance lamps lit | Connected and enabled | FMS whitepaper, 2026 manual |
| Alliance lamps blinking, a second lit, a second dark | Lost connection | FMS whitepaper, 2026 manual, 11 robots on video |
| Alliance lamps dark, amber lit | Emergency stop | FMS whitepaper, one case on video (2026cascmp QM63). The 2026 manual says the alliance lamps blink, but they went dark |
| Amber blinking | Stopped for the rest of autonomous | Manual only. Never seen on video, so this reading is untested |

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

## What it found

38 recordings, 30 of them from SoCal and Curie, 79 lights read: 11 robots lost their connection, in 15 separate losses, and one was stopped. 13 of the losses and
the stop were checked by eye in the pictures, all real. Announcers spoke of three of the 11 as dead or disconnected.

- 2026cascmp QM95: 4123 lost it three times for 27 s each, with 4 to 6 s in between. It did not drive during any of them.
- 2026cascmp QM90: "2710 has lost comms again" comes 2.6 s after its light starts to blink. 973 was gone for 82 s in the same match and nobody said so.
- 2026cur QM11: 4256's light blinks from 79 s to the end. The announcer notices at 136 s that the robot shows no lights.

## What was learned on the way

Each of these gave a wrong reading once and has a test in `tests/field/test_onepass_lights.py`.

- **A light looked for on its own** settled on the match clock when the stored camera was 23 cm off. Its digits changing looked like a light going out.
- **A picture made from the whole match** shows the lower alliance lamp and the amber one as a pair after an emergency stop, which hid the stop.
- **Brightness alone** fails when a camera changes its exposure during the match (2026hop QM2).
- **A nudge of four pixels** (2026cascmp QM25, 139 s) loses the lamps.
- **Graphics and team signs** look like a pair of lamps too, at a score of up to 89. Real lights score 104 to 181. The limit is 95.
- **The last digit of the match clock** scores up to 124. It only hangs beside station 2's light, hence the closer search there. In 2026cascmp QM46 that light
  never came on, and a wider search read the clock as "connected throughout".

## Limits

- **Coverage.** The main camera of a championship or regional field shows two or three of the six lights, mostly Blue 1, Blue 2 and Red 3. The near ends of both walls
  are outside the picture. "unseen" lists the others: nothing is known about those robots.
- **Short losses.** Under about four seconds a loss cannot be told from somebody walking past.
- **Other lights.** 2026utwv, 2026cass and 2026cabl have a single alliance lamp per station, 2026cc has no lights. They all show as unseen. Read so far: SoCal, Curie,
  Hopper and Port Hueneme. Hawaii's picture is too pale: its team signs look more like lamps than its lamps do.
- **Other seasons.** Only 2026's places are measured (`ALONG`). The 2025 runner does not use this.
- **A robot that is bypassed** has a dark light, like one that somebody covers. Both are "unseen".
