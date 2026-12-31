# The announcer in the one-pass pipeline

The models stay separate. The announcer is a step of the match pipeline that runs beside the engine, and its results are checked against the
engine's paths before anybody sees them.

1. **Listen.** Whisper (judge server) writes down the recording's sound with a time for every word, 7 to 12 s a match.
2. **Find calls.** Two sources of candidates: telling words ("stuck", "defense", "cage") next to a named robot, and one multiple-choice question
   for every robot in every sentence. Then a plain yes or no question for each. A small model (Gemma, 4 bits, 9 GB) answers these far better than
   "list everything". Nicknames matter: without them nearly nothing is found.
3. **Check with the cameras** (`calls.look`). Stuck or dead: how long did the robot go without driving, from when to when? Defense: who was against
   whom, for how long? Climbs: the climb verdict of 2025. A robot he only sees lining
   up ran out of time, it did not fail. A call that rests on no telling word is dropped unless the cameras support it.
4. **Hand on.** `calls.json` in the replay folder, the scouting notes (`data/announcer`, with "cameras"), and for 2025 the climbs.

Code: `web/field/onepass/calls.py`. Runs: scorer jobs with the `announcer` setting, `reefscape_run --judge URL`, and `scripts/onepass/announce.py` for
finished runs. Shown at `/layers/<replay>/`, linked from the replay in Studio and in the classic page, and in Studio's list of commentary.

## Results (31 December 2026)

The reviewers were two language models reading the transcripts on their own. Results count where both agree.

| What | Test | Result |
|---|---|---|
| Calls that are right | 8 new matches, version frozen before | 25 of 29 |
| Calls that are found | same | 23 of 34 |
| Effect of the camera check | 14 earlier matches, which also shaped the method | 38 right of 50 before, 38 of 44 after |
| Same matches after two small fixes | not blind any more | 26 of 29 right, 24 of 34 found |
| Failed climbs of 2025 | 23 robots that both picture reviewers saw trying | cameras 8, with the announcer 14, one wrong addition |
| Robots called dead, against the five others at that moment | 2026cur, stored paths, where visible | standing half of the time or more: 86% against 6% |
| Robots called stuck | same | 54% against 27%: stuck robots rock, and stops are common |
| Time, 2025 | whole match with both | 45 to 51 s, 39 to 43 without the announcer |
| Time, 2026 | whole scorer job with both | 117 to 139 s, 109 to 118 without |

Known limits: he follows one or two robots at a time, so no call means nothing. "Moving again" and vague lines ("The CREW is up for Red") are often
missed. A sentence about several robots can be pinned on the wrong one.
