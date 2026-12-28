# SAM 3 tracking

New jobs use [detector tracking and whole-match paths](whole-match-jobs.md). To add masks after scoring, choose **Render SAM 3 overlay** on a saved detector replay. The scorer keeps the existing paths and events.

To run mask propagation during tracking, set `{"tracking_backend":"sam3"}` in the job configuration. This selects base SAM 3 with selective mask propagation and 10 fps in Balanced. The optional SAM 3.1 multiplex builder uses different weights. SAM 2 is a legacy backend.

## Setup

Use the [launcher installation](installation.md). Request access to [facebook/sam3](https://huggingface.co/facebook/sam3) and set the Hugging Face read token in the launcher. The base loader needs the config and checkpoint in the active runtime. An explicit `SAM3_CHECKPOINT` must point to a matching base checkpoint inside that runtime. Git LFS supplies the project detectors and reader weights separately.

```bash
./parallax doctor --models
./parallax benchmark --presets --export my-gpu.json
```

The synthetic test checks the base tracker. For actual camera views and identity, [run a reference match](development.md). Inspect the replay for the actual backend and the job log for propagation errors. A Kalman fallback invalidates a SAM timing.

## SAM 3.1 Object Multiplex (`sam3_multiplex`, default OFF)

`SAM3_MULTIPLEX=1` (or the `sam3_multiplex` per-job knob) swaps the base SAM3
video predictor for Meta's recommended SAM 3.1 entry point,
`build_sam3_predictor(version="sam3.1", ...)`, which builds a joint
multi-object "multiplex" predictor: per Meta, roughly 2x propagation
throughput and about half the VRAM per tracked object versus the base
builder. It dispatches through the same request protocol
(`start_session`/`add_prompt`/`propagate_in_video`/`remove_object`), so the
rest of the pipeline (re-prompting, culling, fusion, identity) is unaffected.

This is **not a pure performance toggle**. The multiplex builder bakes in
different tracking heuristics than the base builder:

| heuristic                     | base | multiplex |
|--------------------------------|------|-----------|
| `new_det_thresh`               | 0.7  | 0.65      |
| `score_threshold_detection`    | 0.5  | 0.4       |
| `suppress_det_close_to_boundary` | off | on      |
| `masklet_confirmation_enable`  | off  | on        |

Lower detection thresholds plus boundary suppression and masklet confirmation
shift mask, re-seed, and occlusion behavior versus the base path -- this is
one reason to measure both accuracy and speed before opting in. See the [historical trials](default-on-ab-2026-07-20.md).

`use_fa3` is always forced `False` when building the multiplex predictor:
its builder default is `use_fa3=True` (FlashAttention-3), which is NOT
installed on this host. Bucket capacity (`max_num_objects` /
`multiplex_count`, builder default 16) is left untouched -- plenty for our
~6-robot rosters, and an untested larger capacity is a bigger risk than the
default.

### init_state offload-kwarg shim (2026-07-20)

"Dispatches through the same request protocol" above turned out to be only
almost true: upstream `Sam3BasePredictor.start_session` unconditionally
forwards `offload_state_to_cpu` into `model.init_state(**kwargs)`, and the
3.1 multiplex model's `init_state` does not accept that parameter (the base
model's does). Result: with `sam3_multiplex` ON, **every** session start
raised `TypeError`, every view logged `Error during propagation` +
`[DEGRADED] sam3: view produced no tracks`, and the job silently ran the
no-SAM3 detector+fusion fallback. Any multiplex "A/B numbers" recorded before
2026-07-20 measured that fallback. See the [July trials](default-on-ab-2026-07-20.md).

The multiplex build branch in `web/field/sam3_tracker.py` now shims the built
model's `init_state` to accept-and-drop the kwarg. The shim is
signature-guarded: if a future sam3 release adds `offload_state_to_cpu` (or a
`**kwargs`) to the multiplex `init_state`, no wrapping happens. Grep any
multiplex run's job log for `Error during propagation` before trusting its
numbers.

## Selective mask propagation (`selective_mask_prop`, default on)

Re-implementation of arXiv 2606.13033 (Holmberg 2026). The reference project
[holma91/selective-mask-propagation](https://github.com/holma91/selective-mask-propagation)
is MIT in its own code but vendors third-party components under other licenses
including GPL-3.0, so rather than vendor it we re-implemented its ~4-file
algorithm surface clean-room over our own predictor protocol, cost units, and
evidence schema.

### The inversion

Every other tracking path in this doc runs SAM propagation on **every**
frame for **every** tracked object: full-frame mask decode, encode, and
memory-bank update, whether or not the object's identity is actually in
doubt. Profiling attributes about 77% of a job's wall clock to that
propagation stage (see the memory notes on job perf), so this was a priority for optimization.

`selective_mask_prop` inverts the architecture: a cheap per-frame
tracking-by-detection (TBD) pass runs on *every* frame for *every* object
(Hungarian assignment on expanded-IoU cost, no GPU), and the expensive SAM3
predictor is invoked **only** inside short windows where the TBD assignment
is actually ambiguous -- a close second-best competitor, or a tracked object
reappearing after a real gap. Outside those windows the TBD box **is** the
tracked output; no mask, no propagation cost. This targets the plan's P2
(propagation is the dominant cost), P3 (most frames are unambiguous -- SAM's
precision is wasted on them), and P4 (paying for precision only where it
resolves an actual ambiguity) findings from the July 2026 tech-upgrade
review.

`selective_mask_prop` (`SELECTIVE_MASK_PROP`) defaults on. Set it to false
for a uniform propagation baseline.

### Knobs

Use the [tracking settings](settings.md#tracking-backend) for current defaults, ranges and aliases. The margin thresholds use 1 minus expanded IoU in the assignment cost. `selective_app_weight` adds appearance evidence for same-colour pairs. Frame budgets use a 5 fps reference and scale with the tracking rate when `frame_knobs_fps_relative` is enabled. The internal `SelectiveConfig` in [selective_prop.py](../web/field/selective_prop.py) also contains thresholds that the settings API cannot change.

### Algorithm, in brief

1. **Per-frame TBD** (`TbdTracker.step`, image-space, no GPU): each frame,
   Hungarian-match live track predictions (constant-velocity) against raw
   per-frame detections on expanded-IoU cost. Each assignment's *margin* is
   the cheapest competing (finite-cost) track's cost minus the winner's cost
   for that detection -- large margin means unambiguous, small margin means
   another track could plausibly have matched instead (paper Eq. 1).
2. **Window construction** (`find_windows`, offline over the completed TBD
   history): a window opens when an assignment's margin drops below
   `selective_margin_entry`, or when a track reappears after
   `selective_gap_trigger`+ missed frames. Any other object whose box
   overlaps a trigger object's box at the entry frame is pulled in too as a
   witness (SAM needs the neighbor prompted or it will bleed onto it).
   Each candidate then runs a **backward seed walk**: walk back from the
   entry frame to find the nearest run of `selective_min_streak` consecutive
   *clean* frames (margin >= `selective_margin_exit`, box not overlapping
   any other object) -- that run's earliest frame is where SAM gets seeded.
   Candidates with no clean seed run are dropped.
3. **SAM3 forward through the window** (`MaskFieldTracker.track_selective`).
   Windows sharing an *episode* (the interval-merged
   cluster described below) are grouped into one predictor session, seeded
   with *only* that group's objects (`solo_ids`) -- other tracked objects
   never enter the SAM session for a window that doesn't need them.
   Propagation runs frame-by-frame through
   `min(selective_window_max_frames, remaining video)`.
4. **Exit state machine** (`ExitMachine`): watches the propagated masks from
   the entry frame onward and closes each window as soon as it has an
   answer. Healthy closes (`clean`, `swap`, `end`) contribute their masks to
   the merged output; everything else is an abort and the TBD-only output
   stands unchanged for that window's frames. States: `stale` (seeded mask
   never covers the TBD box at entry -- SAM never latched on), `degraded`
   (mask goes dark, or its area collapses below `area_degradation` x seed
   area, for `selective_min_streak` frames), `edge` (mask goes dark right
   after sitting near the frame border -- likely exited-frame, not lost),
   `killed` (two windows' masks converge onto the same object, pixel-IoU >=
   `selective_mask_overlap_exit`, for `selective_min_streak` frames -- both
   die; with `selective_kill_coast` on, each killed object then coasts from
   its last confident SAM box for up to `selective_kill_coast_frames` frames
   instead of standing on raw TBD),
   `clean` (mask settles back onto its own TBD box for `selective_min_streak`
   frames -- no identity change, matches the paper's "accept only on
   confident contradiction": SAM ran, agreed with TBD, contributes masks but
   no rename), `swap` (mask instead settles onto a *different* object's box
   -- SAM found an identity swap TBD couldn't see; this is the paper's
   confident-contradiction case and the only one that renames), `end`
   (window hits `selective_window_max_frames` or end-of-video still
   unresolved -- closes healthy since nothing contradicted TBD).
5. **Merge** (`merge_selective_results`): the base stream is pure TBD
   everywhere (`mask=None`, evidence `"tbd"`). `swap` outcomes apply pairwise
   relabeling transpositions (composed chronologically, raw-label side) to
   the whole downstream stream from their entry frame. Then every healthy
   window's SAM masks overlay their oid's entries across `[entry, close]`
   with the real mask, `mask_to_box(mask)`, and evidence `"selective_sam"`
   carrying the frame's `tracker_prob`.

### Episode merging and the SAM budget

Two windows opened independently by Phase B can still need the same stretch
of video -- e.g. a witness pulled into one window's entry frame is also the
trigger object for a second window a few frames later. `cluster_windows`
merges any windows whose padded `[seed_frame - min_streak, entry_frame +
min_streak]` intervals overlap (standard sort-and-sweep interval merge) into
one *episode*, and `track_selective` runs exactly one SAM predictor session
per episode rather than one per window. This is not just a cost win: an
episode's single `ExitMachine` sees every concurrent mask in the group each
step, so the `killed` (mutual mask convergence) and border/edge checks can
actually compare windows against each other -- two windows split across
separate sessions would never observe one another's masks at all.

`selective_sam_budget_frac` puts a hard ceiling on that cost: total SAM
frames fed to any `ExitMachine`, summed across a view's episodes, are capped
at `sam_budget_frac * view_frame_count`. The default, `1.0`, means selective
mode can never cost more SAM propagation than the uniform `track()` path
would have for the same view (the budget bounds propagation frames only;
per-episode `init_state`/prompt cost is separate, and episode merging
strictly reduces it versus the old one-session-per-seed-frame grouping)
-- the motivating case was a qm11 main view
with 17 overlapping windows that, before episode merging existed, drove
`sam_frames` to 213% of uniform (`web/logs/20260719_222247_ec06450f*.log`).
Episodes run in chronological order; one that cannot fit the remaining
budget (a conservative estimate of its minimum cost) is skipped whole
(`dropped_windows` in the stats/log line) so a smaller, later episode still
gets a chance, and those frames' TBD-only output stands unchanged. If the
budget instead runs out in the middle of an episode, propagation stops and
every window still open in that episode force-closes healthy as `end` --
the masks collected up to that point are kept, nothing is discarded.

Note that `selective_window_max_frames` (`120`) is a per-window cap, not a
per-view one -- a single auto-only qm11 view is 181 frames, so one window
can already span most of it. The per-view SAM budget is what actually bounds
aggregate cost; the per-window cap only bounds a single window's worst case.

### Starvation-triggered windows (`selective_starve_windows`, blue-gap v2 fix #1)

Margin, gap, and witness all fire on *ambiguity* -- a close second-best
competitor, or a track reappearing after a real gap. None of them fire on
*disappearance*: a robot that leaves the detector's coverage (e.g. parks
behind an obstruction, presenting only a sliver YOLO never re-fires on)
just has its TBD stream end, permanently, at `max_missed` -- no ambiguity is
ever created, so no window ever opens, and selective mode loses the robot
that baseline's uniform SAM3 keeps tracking (detector-free persistence). See
`docs/selective-mask-prop-blue-gap.md` for the original diagnosis.

`selective_starve_windows` (default `False`, exact no-op when off) adds a
third trigger class in `find_windows`, evaluated after margin/gap and
skipped entirely when the knob is off: an oid never observed again with a
dark tail of at least `selective_starve_trigger` frames running all the way
to the *end* of the sequence (not just a same-length mid-stream gap), whose
last box sits at least `border_margin_px` from every frame edge (an
off-border last box reads as "occluded", not "walked off-screen" --
compare the `edge` exit state), opens a starve candidate entered at that
last-observed frame. The existing backward seed walk, SAM3 propagation, and
exit machine are otherwise unchanged -- starve windows are prioritized
after margin and gap, and spawn no witnesses of their own (a starving
track's neighbors aren't necessarily ambiguous).

Two differences from every other trigger class, both because a starve
window is tracking a robot sliding out of detector view on purpose:

- **Area-degradation abort is skipped.** The `degraded` exit state normally
  fires when a mask's area collapses below `area_degradation x seed area`;
  for a starve window that shrink is the expected signature of a robot
  disappearing behind an occluder, not a sign SAM lost the object. `dark`,
  `edge`, `killed`, and `clean`/`swap` settle still apply unchanged -- only
  the area check is exempted (`ExitMachine._update`,
  `web/field/selective_prop.py`).
- **Its own, uncapped-by-default frame budget.** `selective_starve_max_frames`
  (default `0`) is a per-window cap like `selective_window_max_frames`, but
  scoped to starve windows only; `0` means no per-window cap at all. The
  cost governor for starve windows is the same cross-episode
  `selective_sam_budget_frac` budget every other window draws from -- a
  starve episode that would blow the remaining budget is skipped whole
  (`dropped_windows`) exactly like any other episode.

A starve window still runs through the normal exit machine, so it can
close `swap` instead of `end`/`degraded`: if a fresh, identity-less oid
reappears where the starving track was last seen and its mask settles onto
that new oid's box for `selective_min_streak` frames, the window closes
`swap` and the relabeling transposition re-binds the reappearing stream to
the original identity -- recovering exactly the case a plain
detector-side respawn would otherwise hand a brand-new, unrelated oid.

`selective_stats["triggers"]` counts opened window specs per trigger class
(`"margin"` / `"gap"` / `"starve"` / `"witness"`), and the per-view
`[selective]` log line gains a ` trig={...}` segment showing those counts
(`web/app.py`) -- use it to confirm starve windows are actually opening
before reading outcomes.

### Evidence types and the `mask=None` contract

Three evidence `type`s appear in `sam2_raw` under selective mode (the third
only when `selective_kill_coast` is on):

- `"tbd"` -- `mask=None`, `tracker_prob=None`. The box is the TBD tracker's
  matched/predicted detection; no SAM ever touched this frame/object.
- `"selective_sam"` -- a real mask, carrying the propagated `tracker_prob`.
  Only present inside a healthy window's `[entry_frame, close_frame]` span.
- `"kill_coast"` -- `mask=None`, `tracker_prob=None`. Constant-velocity coast
  of a `killed` object from its last confident SAM box, standing in for the
  raw-TBD entries until a detection re-claims it or the
  `selective_kill_coast_frames` budget expires
  (`_apply_kill_coast`, `web/field/selective_prop.py`).

Every downstream consumer of `info["mask"]` was audited (Task 6) to treat
`mask=None` as a first-class case, not a bug:

- `ground_uv` (`web/app.py`) falls back to the box bottom-center when
  `mask` is None (or `mask_footprint_pos` is off, or the mask is empty).
- `RobotEmbedder`/`_apply_mask` (`web/embedder.py`) return the crop
  unmodified (unmasked) when the mask argument is None -- the DINOv2/DINOv3
  embedding is computed on the plain box crop.
- `_restore_sam2_mask_to_view` (`web/app.py`) returns `None` (not an
  all-False array) when its input mask is `None`, so callers can tell "no
  mask" from "empty mask".
- The HUD mask overlay (`web/app.py`, `HUD_DRAW_ROBOT_MASK`) only draws when
  `mask is not None`; TBD-only frames simply show no silhouette.

### Fallback behavior

`InferenceJob._run_view_tracking` (`web/app.py`) calls `track_selective`
only when `selective_mask_prop` is on. **Any** exception it raises (other
than a user-initiated stop) is caught, logged as
`[selective] FALLBACK view=<name>: <error>`, and the view falls through to
the identical uniform `track()` call used when the knob is off -- a bad
selective run can never lose a view's tracks outright.

### Interaction with other knobs

- `mask_footprint_pos` degrades to box-bottom-center for every frame
  **outside** a selective window, because there is no mask there to derive a
  footprint from (see the `ground_uv` contract above). Inside a healthy
  window it works exactly as it does under uniform tracking.
- `late_seed_backfill` and `propagate_backward` are **no-ops** in selective
  mode. Both are parameters/logic that live entirely inside `track()`'s
  forward-propagation loop; `track_selective` is a separate method that
  never calls into that code path. This is not a gap needing a fix: selective
  mode's per-frame TBD detection already covers every frame from the start,
  so there is no "late-seeded" history left to backfill and no bootstrap
  frame whose earlier history needs a backward pass.
