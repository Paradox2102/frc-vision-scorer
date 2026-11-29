# camera_segments live A/B (Nov 28 2026)

These are full-match jobs on :8004 serving the camera-segments branch. Each arm ran through
`scripts/ab_camera_segments.py`. The calibration store was snapshotted and restored for every arm,
and versions adopted during the A/B were moved to `quarantine/<arm>/`, so none were kept.
GT is the 5-robot qm8 annotation (`full` period, force alignment). The table also includes the
exact-truth Manta sim.

Commits:
- 20118d5f: first A/B, plain knob.
- b612c72c: "fix", which re-solves main first after a detected move.
- 8af4d64a: "bridge", which bridges small-move gaps. Moves of 24 px or less that settle
  are split at their midpoint instead of being cut out.

## GT arms

Columns: `cov` is coverage, `err` is median error in metres, `right` is label correct, `wrong-robot`
is label on the wrong robot, and `sw` is slot switches.

| arm | what | cov | err | right | wrong-robot | sw |
|---|---|---|---|---|---|---|
| q8orig_off | real qm8, no move | 0.819 | 0.457 | 0.636 | 0.117 | 142 |
| q8orig_on | knob on (spurious corner_left split cut 4.8 s) | 0.824 | 0.452 | 0.628 | 0.110 | 137 |
| q8orig_on_fix | same config, re-run | 0.822 | 0.452 | 0.577 | 0.110 | 131 |
| q8orig_on_bridge | spurious split now bridged | 0.811 | 0.452 | 0.572 | 0.100 | 141 |
| main95_off | qm8 + synthetic MAIN move at 95 s | 0.700 | 0.576 | 0.545 | 0.229 | 153 |
| main95_on | knob on, main kept old calib (tag check 0.31 m < 0.50 gate) | 0.707 | 0.576 | 0.556 | 0.234 | 139 |
| **main95_on_fix** | main re-solved first (pose re-solve 0.03 m) | **0.793** | 0.480 | **0.596** | **0.112** | 117 |
| cl70_off / on | qm8 + synthetic corner_left move at 70 s | 0.815 / 0.818 | 0.465 / 0.463 | 0.653 / 0.663 | 0.090 / 0.090 | 108 / 124 |
| crbump80_off / on | qm8 + synthetic corner_right bump at 80 s | 0.788 / 0.813 | 0.451 / 0.463 | 0.654 / 0.648 | 0.100 / 0.094 | 107 / 142 |
| msim_orig_off | Manta sim, no move (ceiling) | 0.822 | 0.306 | 0.741 | 0.022 | 43 |
| msim_cr60_off | sim + corner_right move at 60 s (corner dropped) | 0.680 | 0.419 | 0.583 | 0.256 | 72 |
| msim_cr60_on (+rep) | knob on, deterministic (rep identical) | 0.631 | 0.406 | 0.546 | 0.236 | 78 |

Two notes on noise:
- q8orig_on and q8orig_on_fix had identical configs and differ by 5 points on `right`. That is
  the run-to-run noise for `right` on qm8. Coverage and wrong-robot are stable to about ±0.01.
- Jev returned 100% errors in every arm (`ok 0`), so window and identity reads ran without Jev.
  This was the same in every arm, but absolute `right` numbers are lower than they would be with Jev.

## Real-move matches without GT (proxy: visible robots per frame, from the live radar)

qm41 has a real main move at 17.7–24.3 s (16 px slow creep) and corner_left moves at 28.6 s
(93 px) and 85.6 s (14 px).

| arm | whole match | 17–25 s | after 25 s |
|---|---|---|---|
| off | 4.61 | 4.80 | 4.58 |
| on | 4.48 | 2.98 | 4.64 |
| on_fix | 4.51 | 2.98 | 4.67 |
| on_bridge | 4.56 | **4.94** | 4.62 |

## Findings

1. **A big main move only recovers with re-solve-first** (b612c72c). The pre-move main
   calibration passed the 0.50 m tag check at 0.31 m, but it was wrong enough to roughly double
   wrong-robot labels. Re-solving first recovered most of the gap to the no-move run
   (cov 0.70 → 0.79 against 0.82; wrong-robot 0.23 → 0.11 against 0.12).
2. **Small slow moves should be bridged, not cut** (8af4d64a). The 16 px creep on qm41 cut main
   for 7.4 s. Bridging brings 17–25 s back to the OFF level, and the late corner_left segment is
   still re-solved. The spurious qm8 corner_left split (an occluding robot, 0.9 px "move") is also
   bridged now.
3. **Corner moves on real qm8 (cl70, crbump80): small or neutral gains.** OFF drops the moved corner
   for the whole match, and qm8's main covers most of what the corner sees.
4. **The synthetic sim corner_right move is not recovered (open).** The slice calibration is 7.3 px
   from truth. Even so, after the move ON ≈ OFF (seg1 cov 0.70 vs 0.73, against 0.89 unmoved), and
   corner_right's slotted detections per frame roughly halve. The live radar matches the unmoved
   run before the move (except one 16 s stretch). The lower pre-move GT score comes from
   whole-match finalize carrying post-move trouble backwards. This points at detection or
   association on the warped synthetic view, not calibration. It has not been traced further.
5. Cost: segmentation takes 7–26 s per job, plus 5–35 s per re-solved segment.
