# The announcer in the one-pass pipeline

The models stay separate. The announcer is a step of the match pipeline that runs beside the engine, and its results are checked against the
engine's paths before anybody sees them.

1. **Listen** (`ear.py`). Whisper large-v3-turbo writes down the recording's sound with a time for every word. It runs in the scorer itself and
   takes 2.8 GB at most. With 6 GB of the graphics card free it listens while the engine watches, else afterwards.
2. **Find calls** (`reader.py`). Every robot named in a sentence or in the two before it gets one question: what is said about it? A network of
   22 million weights (`models/onepass/calls.pt`, 46 MB) answers with a chance for each of nine kinds, half a second a match. It never sees a name: the
   robot in question is "me", the others are partners and opponents. Names are found by number, nickname, or the start of a long nickname, also when
   misheard. Nicknames matter: without them nearly nothing is found.
3. **Check with the cameras** (`calls.look`). Stuck or dead: how long did the robot go without driving, from when to when? Defense: who was against
   whom, for how long? Climbs: the climb verdict of 2025. A robot he only sees lining up ran out of time, it did not fail. A call the reader is not
   sure of is dropped unless the cameras support it.
4. **Hand on.** `calls.json` in the replay folder, the scouting notes (`data/announcer`, with "cameras"), and for 2025 the climbs.

Runs: scorer jobs with the `announcer` setting, `reefscape_run --announcer`, and `scripts/onepass/announce.py` for finished runs. Shown at
`/layers/<replay>/`, linked from the replay in Studio and in the classic page, and in Studio's list of commentary.

## From Gemma to a small reader (31 December 2026)

The first version asked Gemma E4B about 75 questions a match and needed a server with 9 to 17 GB of graphics memory. Same transcripts, same camera check, same
truth (two language models that read the transcripts on their own; found counts what both list, right counts what at least one lists):

| Matches | Gemma found | Gemma right | Small reader found | Small reader right |
|---|---|---|---|---|
| 8 matches kept for one last test | 24 of 34 | 26 of 29 | **30 of 34** | 34 of 39 |
| 14 matches, used to choose the limits | 38 of 63 | 39 of 44 | **53 of 63** | 61 of 72 |
| Of all 32: 26 from events it learned from | 77 of 116 | 94 of 103 | 97 of 116 | 124 of 146 |
| Of all 32: 6 from other events | 20 of 28 | 29 of 35 | 22 of 28 | 31 of 42 |

The 32 matches include ten with my own notes instead of two readers. None of them was in the training.

| Whole match with the announcer | Gemma | Small reader | Small reader, at most 3.5 GB |
|---|---|---|---|
| 2026 (casnd QM14) | 122 s, 13.2 GB, 13 GB RAM | 94 s, 4.1 GB, 4.3 GB RAM | 111 s, 2.8 GB, 4.7 GB RAM |
| 2025 (gal QM41) | 45 to 51 s | 43 s, 4.9 GB, 5.0 GB RAM | 51 s, 2.8 GB, 5.2 GB RAM |

On an M5 Pro Mac (24 GB) he is heard after the engine, which adds 28 to 33 s: 2026cur QM8 takes 130 s and 2025hop QM2 141 s
([more](one-pass-hardware.md#on-a-mac)). QM8 gave six calls, all correct by the transcript and backed by the cameras. QM2 gave one, a climb, also correct by
the transcript. Two matches say that it works there, not how often it is right.

What was learned on the way:

- **Labels.** 390 transcripts were read once by a careful language model, 2,500 labels. Gemma's own answers were no good as a teacher: it called "pick up coral
  off the floor" a climb and "3970 and 973 have climbed" none.
- **Start.** The same data with a network that knew no English gave an average precision of 0.44 for "defends" and 0.32 for "defended". Starting from
  all-MiniLM-L6-v2 (Apache 2.0) gave 0.89 and 0.83. Whisper's own word vectors are no help: they hold how words sound ("stuck" is next to "struck").
- **Rare things.** No announcer said that a robot tipped over in 390 matches. `scripts/onepass/calls_extra.txt` has sentences written by hand for that and for
  broken parts, with near misses ("almost tips but saves it"). Nothing is known about how well "tipped" works in real matches.
- **Three networks instead of one** found one or two calls more. Not worth 90 MB.

Train it again with `scripts/onepass/calls_train.py`. Transcripts and labels are not in the repository.

## Other results

| What | Test | Result |
|---|---|---|
| Failed climbs of 2025 | 23 robots that both picture reviewers saw trying | cameras 8, with the announcer 13 (Gemma 14), one wrong addition |
| Robots called dead, against the five others at that moment | 2026cur, stored paths, where visible | standing half of the time or more: 86% against 6% |
| Robots called stuck | same | 54% against 27%: stuck robots rock, and stops are common |

Known limits: he follows one or two robots at a time, so no call means nothing. With a new announcer about one call in four is wrong, mostly who defends against
whom. "Moving again" is often missed. On the processor alone a minute of sound takes about 1.8 minutes.
