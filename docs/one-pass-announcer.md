# The announcer in the one-pass pipeline

The models stay separate. The announcer is a step of the match pipeline that runs beside the engine, and its results are checked against the
engine's paths before anybody sees them.

1. **Listen** (`ear.py`). Whisper large-v3-turbo writes down the recording's sound with a time for every word. It runs in the scorer itself and
   fits in 3.3 GB. With 6 GB of the graphics card free it listens while the engine watches, else afterwards. In the US it listens for English. At any
   other event it first finds out which language is spoken, from six half minutes of the recording.
2. **Find calls** (`reader.py`). Every robot named in a sentence or in the two before it gets one question: what is said about it? A network of
   22 million weights (`models/onepass/calls.pt`, 46 MB) answers with a chance for each of nine kinds, half a second a match. It never sees a name: the
   robot in question is "me", the others are partners and opponents. Names are found by number, nickname, or the start of a long nickname, also when
   misheard. Nicknames matter: without them nearly nothing is found. There are two such networks, see [other languages](#other-languages).
3. **Check with the cameras** (`calls.look`). Stuck or dead: how long did the robot go without driving, from when to when? Defense: who was against
   whom, for how long? Climbs: the climb verdict of 2025. A robot he only sees lining up ran out of time, it did not fail. A call the reader is not
   sure of is dropped unless the cameras support it.
   Calls about a dead, stuck, broken or tipped robot also say what the light over its driver station showed, if it could be seen ([station lights](one-pass-lights.md)).
4. **Hand on.** `calls.json` in the replay folder, the scouting notes (`data/announcer`, with "cameras"), and for 2025 the climbs.

Runs: scorer jobs with the `announcer` setting, `reefscape_run --announcer`, and `scripts/onepass/announce.py` for finished runs (both with `--abroad` for
events outside the US). Shown at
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

Train it again with `scripts/onepass/calls_train.py`. With `world` it trains the reader for other countries. Transcripts and labels are not in the repository.

## Other languages

| Event | Speech | Reader |
|---|---|---|
| In the United States | English | `calls.pt`, 46 MB, English only |
| Anywhere else, or place unknown | found out: English, Spanish, Portuguese, French, Hebrew, Turkish or Chinese | `calls_world.pt`, 100 MB, all seven |

The place is the event's location from The Blue Alliance (`calls.abroad`). Events outside the US are saved with their country from now on.

Tested on 32 matches of 2026 from Monterrey, Laguna, Osasco, the Israeli championship, Québec, Shanghai and İstanbul. None was in the training, and two
language models read the transcripts on their own for the answers. There are no camera calibrations for these events, so this is by ear alone. In real
use the cameras drop many of the wrong ones.

| 32 foreign matches | Calls found | Calls right |
|---|---|---|
| English reader | 4 of 87 | 4 of 17 |
| Reader for the world, first try | 43 of 87 | 49 of 99 |
| After better names, joined words and limits from real matches (tuned on training matches, but no longer a blind test) | **40 of 87** | **44 of 71** |

By language: Spanish 6 of 9 found, Chinese 6 of 9, French 2 of 4, Portuguese 4 of 12, Hebrew 18 of 46, Turkish 1 of 1. On the 32 English test matches it
finds 114 of 144 calls with the cameras, the English reader 120.

- **Trained on** the 390 English matches, parts of them in the six other languages (Gemma E4B translated them on this PC, with every name replaced by its
  number), and 54 real foreign matches from 2016 to 2026 read by a language model: 283 labels.
- **Names** are the hardest part. Hebrew names are compared by their consonants (פרימו is PRIMO). Of the labelled robots in the Hebrew training matches 90% are
  recognised. A team that is called something else than its name on The Blue Alliance is missed, unless it is in `reader.SPOKEN`.
- **Defense** is described in the most ways, and who blocks whom is easily turned around.
- Local expressions matter more than translations. More labelled matches from Israel and Brazil would help most.
- The words shown for a call stay in the original language.

## Other results

| What | Test | Result |
|---|---|---|
| Failed climbs of 2025 | 23 robots that both picture reviewers saw trying | cameras 8, with the announcer 13 (Gemma 14), one wrong addition |
| Robots called dead, against the five others at that moment | 2026cur, stored paths, where visible | standing half of the time or more: 86% against 6% |
| Robots called stuck | same | 54% against 27%: stuck robots rock, and stops are common |

Known limits: he follows one or two robots at a time, so no call means nothing. With a new announcer about one call in four is wrong, mostly who defends against
whom. "Moving again" is often missed. On the processor alone a minute of sound takes about 1.8 minutes.
