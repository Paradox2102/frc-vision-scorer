# Detection coverage in whole-match paths

20 December 2026 · [Per-match counts](whole-match-coverage-2026-12-20.csv) · [Recordings and references](whole-match-corner-holdout-2026-12-20.md) · [Offline runner](../scripts/whole_match.py)

The extra scan found a nearby observation on **563 more of 11,321 checks** in the three standard simulations. Correct team identity within 1 m improved from **90.45% to 93.29%** after path optimization. Main-visible accuracy reached 95.35%. The remaining corner-only errors keep the overall result below 95%.

These are paired development results on nine previously scored recordings. I used QM116 and Oklahoma QM33 to develop the method and Orlando QM33 to diagnose a duplicate. A fresh evaluation is still needed. The scan is optional and runs offline. The live tracker and model weights are unchanged.

## Where the detections helped

Each cell compares the previous corner rescan with the new pass including the optional full-robot detector. A nearby observation means at least one accepted input to the path solver within 1 m at the closest processed frame, regardless of name or alliance. Several nearby robots can share this diagnostic hit. Correct identity uses the scorer's one-to-one spatial matching. A missed robot stays in the denominator.

| Reference | Checks | Nearby observation | Measured correct | Correct including estimates | Wrong IDs |
|---|---:|---:|---:|---:|---:|
| Standard simulations | 11,321 | 9,790 → 10,353 | 9,409 → 10,034 | 10,240 → 10,561 | 95 → 44 |
| Main visible | 9,085 | 8,243 → 8,577 | 7,951 → 8,358 | 8,477 → 8,663 | 68 → 26 |
| Corner only | 2,236 | 1,547 → 1,776 | 1,458 → 1,676 | 1,763 → 1,898 | 27 → 18 |
| Stress simulations | 7,690 | 6,501 → 6,837 | 6,238 → 6,565 | 6,878 → 7,006 | 116 → 109 |
| Main visible | 6,061 | 5,416 → 5,674 | 5,240 → 5,495 | 5,626 → 5,730 | 91 → 96 |
| Corner only | 1,629 | 1,085 → 1,163 | 998 → 1,070 | 1,252 → 1,276 | 25 → 13 |
| Broadcast main marks | 97 | 89 → 91 | 86 → 89 | 87 → 90 | 1 → 0 |
| Broadcast corner marks | 63 | 62 → 62 | 42 → 43 | 42 → 44 | 5 → 4 |
| Midwest QM34 after the camera pan | 19 | 18 → 19 | 18 → 18 | 18 → 18 | 0 → 0 |

Simulation main and corner rows partition each total. Standard and stress runs used the same camera rig. Stress runs include robots with only two numbered faces. The broadcast marks are sparse, repeated and taken at different times. They cannot establish whole-match broadcast accuracy. All five net gains on the three QM33 broadcasts came from Oklahoma, including two checks on team 1209 behind the near rail. The later pile of fuel still hides its bumper.

Of the 368 standard corner misses previously lacking any observation within 1 m and ±100 ms, 117 now have one. The comparable stress count was only 17 of 294. On QM116 the body detector followed team 11304 even when its bumper dropped below the right panel. This one robot accounted for 94 of the 140 newly correct standard corner samples. Those samples are highly correlated.

## What each step added

| Pass | Standard correct / wrong | Stress correct / wrong |
|---|---:|---:|
| Previous corner recovery | 10,240 / 95 | 6,878 / 116 |
| Add numbered bumpers at 960 pixels | 10,463 / 51 | 6,992 / 104 |
| Also accept supported positions without a number | 10,482 / 53 | 6,982 / 110 |
| Also use full robot boxes | 10,561 / 44 | 7,006 / 109 |

1. Keep the 640-pixel corner search. A previous experiment replacing it with 960 pixels lost useful detections. The additional 960-pixel pass scans all three views on the tracker’s actual source frames, including 255 Oklahoma autonomous frames missed by a zero-based stride. No boxes are shifted between timestamps. The loader accepts one floating-point rounding step when reconstructing source fps and still verifies the recording, layout, roster, stride and scan grid.
2. Use the same bumper model and S1 reader, with a 0.01 detector floor and minimum side of 9 pixels. New numbered boxes follow the [existing corner rules](whole-match-corners-2026-12-20.md). A position without digits needs one consistent same-colour team in two other nearby frames in the same view, pose and period. A trial admitting boxes on confidence alone added 21 wrong main-view IDs on QM116.
3. Optionally run the local det_v5 YOLO26l checkpoint (SHA-256 prefix `be5f2624a0b4ab5`). Link overlapping bodies for less than half a second between detections, within a single view, pose and processing period. Require three detections, at least one with confidence 0.35, and exact digits for one team on two distinct frames in or next to the sequence. Project a point 90% down the box onto the bumper plane. This is approximate, particularly for clipped bodies. A retained body supplies position and alliance only. The solver gets no extra number vote. Skip occupied locations and bodies already accounted for by an accepted number, including a corroborated non-exact read. This last rule removed a duplicate of 801 that had drawn 3932 onto its position at Orlando frame 600.

## Regressions and validation

All five simulations improved on balance. Standard simulations gained 339 correct assignments and lost 18, while stress simulations gained 158 and lost 30. At 0.5 m, standard correct rose from 9,895 to 10,149 and stress from 6,600 to 6,719. Wrongly named robot-time fell from 23.75 to 11 seconds on standard and from 29 to 27.25 seconds on stress.

- QM109 gained 93 correct overall. Main-visible wrong IDs increased by eight, while corner-only wrong IDs fell by ten. The count of short-gap path switches rose from 33 to 37 and false continuations from 6 to 10. Check 7421 and 6366 during close approaches. With estimates removed, main-visible wrong IDs fell by four.
- QM118 lost five checks on 11167 near frames 4132–4162. An estimate for 6417 overlapped its position. The 90th percentile position error rose from 0.385 to 0.397 m. The full match still gained 38 correct.
- Next, validate the new detections on fresh events and test whether estimates can yield to stronger measured evidence during crossings. Keep live defaults unchanged.

## Reproduce

Use the [previous study's inputs and scoring rules](whole-match-corner-holdout-2026-12-20.md) with an unedited completed job and its archived poses. The baseline is `2c2e0fab6` with corner recovery. The new runner accepts the same inputs.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.whole_match "$RUN" "$VIDEO" \
  --uploads "$UPLOADS" --reads "$PANEL_PACKET" --corner-reads "$CORNER_PACKET" \
  --recover-coverage --robot-weights runs/train/det_v5_yolo26l_1280/weights/best.pt \
  --out .parallax-dev/hindsight/coverage-check --gt-dir "$GT_DIR"
```

Omit `--robot-weights` for the bumper-only pass. Omitting `--corner-reads` triggers the 640-pixel corner scan automatically. Reuse the new packet with `--coverage-reads PATH` in place of both `--recover-coverage` and `--robot-weights`. Use a new output directory each time. The optional GT directory scores after solving. The diagnostic digits row uses only numbered supplemental reads with the existing consensus filter.

The [CSV](whole-match-coverage-2026-12-20.csv) uses `recover`, `digits`, `bumper` and `full` in table order. Each row compares against the corresponding baseline with or without estimated positions. The nearby columns count observations before assignment, using the closest tracker frame or any frame within ±100 ms. The final columns count prior misses with no observation in that window and how many now have one.

I replayed the same traces, calibration versions, rosters, S4 embeddings and references in each arm. The baseline reproduced all nine saved paths. The combined QM116 scan reproduced all 34,510 cached boxes and reads, and replaying that packet reproduced the final paths byte for byte. With standard and corner packets cached, preparing QM116 including the extra scan and S4 took 208 s on a local RTX 3090 under concurrent load. Solving took under one second. New cloud cost was $0.
