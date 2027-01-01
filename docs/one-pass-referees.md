# The officials in the one-pass engine

The cameras sometimes show what a referee does about a foul. The engine reads two things and joins them with the [foul calls](one-pass-fouls.md):

| What | How it looks |
|---|---|
| Foul signal | One arm holds the flag overhead, the other points at the offence. About a second long, half of them 2 to 3 seconds before the points show |
| Count of a pin | The flag stays low, the other arm swings overhead about every 1.2 seconds, 3 to 13 times |

1. **Follow the officials** (`referees.Watch`). In a thread beside the pass, people are searched once a second in the main picture (YOLOv8 nano). Officials wear vertical
   stripes, the head referee a strong yellow. Everybody else is dropped.
2. **Is an arm up?** (`referee_net`). Three pictures a second of each official go through DINOv2-small as published, and a trained line through what it sees
   (`models/onepass/referees.pt`, 35 kB) gives one number.
3. **What does it mean?** (`referees.read`). Up and held is a foul signal. Three or more swings 0.6 to 2.1 seconds apart are a count.
4. **Join** (`fouls.join`). A signal up to 6.5 seconds before the points belongs to that call. One without points is listed on its own when it is strong, or when the official
   result has more foul points than the screen ever showed: a warning, or a foul entered after the match. A count becomes the cause of a call within 8 seconds (G418), and
   names the two opponents that were within 1.6 m of each other meanwhile.

Results are in `fouls.json` (`signal` of a call, `signals`, `counts`). `/layers/<replay>/` lists them and draws a ring around the robots they are about ([states](one-pass-fouls.md)). Needs the ball counter, so 2026 only.

Checked with full jobs: in 2026cabl QM28 a referee counts four swings, and the foul after it reads "2102 pinned 9408", which the picture shows. In 2026cur QM8 the head
referee signals a major foul that the scoreboard never showed and The Blue Alliance has.

**Time:** not measurable. 2026cur QM8 took 98.6 and 96.7 s without this step, 97.4 and 94.0 s with it (RTX 3090, runs in turn). It adds 0.8 GB of graphics memory. DINOv2-small (90 MB) is downloaded from Hugging Face on first use; without it the match only lacks its referee signals.

## How good is it?

Trained on clips of 171 penalty matches from 2024 to 2026 and of timed calls at Curie and SoCal, labelled by eye. Every number is from events that the fit had
not seen (`scripts/onepass/train_referees.py`, five groups of events).

| | |
|---|---|
| Clear foul signals found | 131 of 223 |
| Counts read as counts | 13 of 40, 6 more as foul signals |
| Other signals, real ones among them | 0.8 a match |
| Wrong counts | 0.05 a match |

DINOv2 found many of these clips in the first place, which flatters it. A test without labels: windows of 7 seconds before 309 timed calls against 141 quiet windows.
At a limit that one quiet window passes, it sees a signal before 21% of the calls.

Whole recordings with the live code, 30 penalty matches of 15 events with 120 known signals and counts:

| | |
|---|---|
| Officials followed at that moment | 117 of 120 |
| Signals and counts found | 101 of 120. Most of these clips were learned from, so this tests the following, not the reading |
| Signals without points that were wrong, looked at one by one | 0.3 a match at the limit for a signal on its own, 0.9 at the one for a match with points missing |

- **Most calls stay without a signal.** An official is in view for about nine of ten, but only about one in five shows anything that a person can recognise either.
- **Counts need more variety.** Nearly all examples come from Beach Blitz and 2025 caph.
- **Following people was the weak part.** The finder loses somebody just when an arm goes up, so they are looked at where they stood for three more searches. Clothes are judged
  over the last six seconds: since the start of the match, a referee who takes a spectator's place never looked like one.
- **Yellow** is the head referee's colour and that of volunteers at some events. With more than 1.3 people in yellow at a time it is ignored.
- **What fools it:** hands on the head or at a headset, blurred officials on the far side with balls in front, and officials cut by the edge of the picture.

## What did not work

- **A small network that copies DINOv2** (1 and 3 million weights, three rounds). It found half as many signals. A match has some 1,500 pictures of officials, so the big
  model takes half a second and there was nothing to gain.
- **Learning the rhythm.** With 40 counts a network remembered the referees instead. The rule needs no training.
- **Pins from robot positions**, see [foul calls](one-pass-fouls.md#what-did-not-work).
