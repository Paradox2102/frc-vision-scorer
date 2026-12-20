# Recovering corner observations in whole-match paths

20 December 2026 · [Per-match counts](whole-match-corners-2026-12-20.csv) · [Previous transfer study](whole-match-transfer-2026-12-20.md) · [Offline runner](../scripts/whole_match.py)

The extra corner pass raised correct identity within 1 m on the two woven simulations from **89.59% to 93.08%**. Most of the gain came from robots largely outside the main view. On the three broadcasts, using the accepted camera poses accounted for most of the gain. Keep the extra scan optional. It costs another video pass and lost a few correct positions on the earlier broadcasts.

## Paired replay

These are pooled counts on the same processed, visible samples in every arm. A miss stays in the denominator. Wrong counts include only a nearby robot with a different name. All columns except the last count correct identities.

| Reference | Samples | Checkpoint | Updated, no rescan | With rescan | Wrong, checkpoint → rescan |
|---|---:|---:|---:|---:|---:|
| Woven QM103 and QM106, all | 7,560 | 6,773 | 6,775 | 7,037 | 61 → 31 |
| Main visible | 5,861 | 5,634 | 5,636 | 5,688 | 33 → 21 |
| Corner only | 1,699 | 1,139 | 1,139 | 1,349 | 28 → 10 |
| Three broadcasts, main marks | 150 | 141 | 142 | 143 | 0 → 0 |
| Three broadcasts, corner marks | 71 | 43 | 53 | 54 | 10 → 7 |
| Earlier four labelled broadcasts | 12,817 | 12,366 | 12,367 | 12,362 | 43 → 43 |
| Earlier simulations QM37 and QM63 | 7,407 | 7,021 | 7,020 | 7,108 | 14 → 9 |

The first two visibility rows partition the woven simulation total. Corner only means less than 50% visible in the main view and at least 50% visible elsewhere. The sparse broadcast marks use different timestamps for the main and corner views. A robot marked in a corner may also be visible on main. Click placement matters, particularly on the far wall.

I used San Gabriel QM31 and simulation QM106 to choose the changes, then applied the same settings to the other nine recordings. These reuse previous evaluation data. They measure the change on those recordings and do not establish accuracy at new events. The diagnostic replay of Hueneme Port retains its prior main-camera movement warning. The standard runner continues to reject degraded jobs. Excluding Hueneme, the other two broadcasts improved from 27 to 35 correct out of 44 corner marks.

- QM106 went from 562 to 725 correct corner-only positions out of 907. Team 1477 accounted for 95 of the net gain. QM103 went from 577 to 624 out of 792. Across the pair, 241 corner-only positions became correct and 31 previously correct positions were lost. Counting measurements alone gives 1,094/1,699. Estimates still contribute substantially.
- Hueneme improved from 16 to 19 of 27 corner checks, San Gabriel from 15 to 21 of 25, and Chezy from 12 to 14 of 19. The Chezy right corner stayed disabled. At San Gabriel frame 2400 an estimate for 5851 had overlapped a measured 599. The updated path leaves 599 visible. Frame 1200 remains ambiguous on visual review. All original marks were retained.
- On earlier broadcasts, Curie QM8 gained three net correct samples and Hopper QM45 lost seven. Four of the losses were team 1259 at source frames 3644–3689. San Diego QM14 and 2025 Hopper QM2 had unchanged totals. Check those losses and new venues before any live integration.

## What changed

1. Projection and drawing now resolve the recorded camera version at each frame. They accept both kept and adopted poses. A gap, ambiguous segment, missing version, dropped camera or endgame cutoff supplies no corner reads. For segmented cameras the last outcome alone cannot identify the pose for earlier frames. The separate historical archive study retains its kept-only rule.
2. An estimate within 0.45 m of a measured robot yields only if exact bumper digits support that measured team within 0.5 m. Broad suppression without this check lost correct samples on QM106.
3. The optional second pass uses the existing detector at 640 pixels and S1 on the corner panels. Lowering the box threshold to 0.01 and the minimum side to 9 pixels found more useful small bumpers than a 960-pixel trial on QM106. The main pass stays at 0.40 and 20 pixels. Standard reads have priority. Additional boxes need a roster and colour match, then exact digits or a confident decode supported by two other frames in the same view, pose and processing range. The time window is ±0.4 seconds with a distance limit of 0.5 m plus 3.5 m/s times elapsed time. The algorithm discards nearby duplicates in the same view.

The solver has no access to evaluation labels. The checkpoint is `b17906e1e`. The five transfer replays reproduced its saved paths, and the other six matched the original sample and correct counts. The comparison uses the same final trace, source clock, standard reads, roster, S4 features, calibration files and references for each arm. The local rescan took about 28–72 seconds per recording on an RTX 3090 under varying concurrent load. Concurrent work affected these times.

## Reproduce

Follow the [capture or extended-trace procedure](whole-match-2026-12-20.md#reproduce). For a finalized extended trace with an existing standard packet, run the following from the scorer checkout.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.whole_match "$RUN" "$VIDEO" \
  --uploads "$UPLOADS" --reads "$PANEL_PACKET" --recover-corners \
  --out .parallax-dev/hindsight/corner-comparison
```

Use a new private output directory per run. Replace `--recover-corners` with `--corner-reads PATH` to reuse a saved `corner-reads.json`. The packet must match the primary video, grid, crops, frame count, roster and weights. Omit both options for the updated solver without the second pass. Live scorer settings are unchanged.

In the CSV, `baseline` denotes the checkpoint, `regular` includes accepted refits and overlap handling, `recover` adds the second pass and `recmeas` excludes its estimated positions. Gained and lost count changes in correctness from the checkpoint. Dense evaluation uses the existing 0.25 s grid with up to 1 s of reference interpolation. Sparse main and corner evaluations score their respective marked frames with both intervals set to zero. Use the [overlay command](whole-match-transfer-2026-12-20.md#reproduction-and-review) to inspect detached paths.
