# Native game scoring

`scoring.start(config)` allocates a game with state scoped to a single video.
The caller provides replay identifiers, year, source FPS, resolved settings,
camera calibrations and crops, field size and alliance team arrays. Crops
are integer `[x, y, width, height]` in broadcast coordinates. Pass
`vision.hub_prisms(field)` for 2026 and `scoring.reef_faces(field)` for
2025. The latter uses the surveyed season's tag positions and rotations.

The 2026 priors in `match13` are keyed by team, with `auto_xp`,
`teleop_xp` and `total_xp`. The optional `tba_hub_scores` contains blue and
red hub scores with `autoCount`, `teleopCount` or shift counts. Without
these totals the attribution pass uses the filtered scoreboard observations.
For 2025 supply the raw TBA `score_breakdown` dictionary, plus the periods
from the clock prescan. The two official reef snapshots establish which
branches filled, which lost a piece and how many trough additions belong
to each period. Missing timestamps or unidentified teams stay unassigned.

## Frame loop

Pass skipped broadcast frames to `scoring.observe` in source order. For
each detector frame, pass a BGR `vision.Frame`, `scoring.FrameData` and a
map of camera crops to `scoring.step_views`. Image processing uses
`scoring.ImageOps` and `vision.Media`. Input data uses replay field names.

```json
{
  "frame_num": 120,
  "processed_frame_num": 10,
  "period": "auto",
  "t_match": 2.1,
  "remaining": 17.9,
  "blue_score": 3,
  "robots": [
    {"robot_id": "B1", "slot": "B1", "team_number": 42, "alliance": "blue",
     "field_pos": [2.4, 3.7], "box": [110, 400, 180, 470],
     "state": "visible", "confirmed": true, "ambiguous": false}
  ],
  "cameras": {
    "main": {
      "balls": [{"box": [170, 330, 182, 342], "conf": 0.8}],
      "hubs": [{"box": [230, 220, 345, 360], "alliance": "blue"}],
      "robot_xyxy": [[110, 400, 180, 470]], "persons": [], "pieces": null
    }
  }
}
```

Source frame numbers and match-clock seconds are separate. Camera boxes
use local pixels. A null or absent `pieces` selects classical peak
detection. An empty array means the detector ran and found no pieces.
The score fields are nullable raw OCR results. The update contains the
filtered scores, new scoring events, and running points keyed by
`robot_id` with a slot fallback. The pure `scoring.step` accepts
precomputed launches and detections for replay-only analysis.

With the optional 2026 LaunchNet checkpoint, call `scoring.launch_inputs`
first on the same frame. Each robot has a raw channel-first uint8 clip
of shape `[18, 96, 96]` and eight float32 scalars. The model normalizes
the clip by 255. Send its output probabilities keyed by robot in
`FrameData.launch_net`, including an empty map during warm-up. Omitting
the map enables the classical launch detector.

## Replay finalization

Call `scoring.finish(mut game, replay)` with final replay `frames` and
`status`, and merge the returned fields into the replay summary. This
flushes pending trajectories, resolves corner and final identity evidence,
and reconciles actual score changes with the launch timeline. Call
`scoring.write_sidecars(game, directory)` after the draw log closes.

- `floor_fuel.json.gz` contains the 2026 sparse density grid, piece and
  cluster tracks, launch activity, individual airborne trajectories,
  volleys and attribution evidence.
- `reef_events.json` contains the 2025 branch and trough timeline, team
  attribution evidence, official snapshots, staged algae removals,
  processor and net scores, endgame cage assignments and ground tracks.
  The single-pass ground tracker samples a median carpet background
  as frames arrive and applies delayed robot occlusion and staged-piece
  filtering to detections after the replay. Earlier observations use local
  contrast until all three background frames arrive.
  The reader uses calibrated crop geometry. Match-specific empirical
  masks and hand-label evaluation files are optional research inputs
  outside this replay contract.
- The robot-height sidecar uses the final replay tracks and draw boxes
  when the calibration version and a complete replay are available.

Run `blood test scoring` and `blood lint scoring` from `web`. The native
tests use synthetic frames and trajectories and require no model service.
