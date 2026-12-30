# Run a reference match

[Code map](code-map.md) · [Settings](settings.md) · [Experiments](experiments.md) · [Hardware reports](../benchmarks/README.md)

## First match

Use a checkout with the [models installed](installation.md) and a TBA key. Run commands from the repo root on the scorer host. Docker users run the client on the host too. It uses the mounted checkout and the loopback port. With no native environment, `uv` supplies the [client packages](../launcher/requirements-dev.txt). Have curl, FFmpeg and Deno on the host. For a remote GPU use the [SSH forwards](../launcher/README.md#ssh-and-headless-machines).

In one terminal, verify the selected runtime and prepare the source video before loading the event.

```bash
./parallax config
./parallax doctor --models
./parallax dev list
./parallax dev prepare 2026cur_qm8
./parallax start
```

In a second terminal in the **same checkout**, run a baseline.

```bash
./parallax dev run 2026cur_qm8 --name baseline
./parallax dev evaluate --latest
```

The first run loads the event if needed and checks the roster and calibration. If it pauses for calibration, visit [Calibrate](http://127.0.0.1:8004/calibrate) in the scorer. Wait for the solve, check the wireframe against the field in **each** view and correct or confirm it. Repeat the run command. Use `--port` if the scorer has a temporary port override. `--dry-run` checks video decoding and configuration without submitting anything.

This uses the running app and its database, including saved calibration and event context. Use a development checkout, especially for calibration changes. The client turns off Google Drive uploads for its jobs. Check any separately configured RoboRecon auto-push and hosted reader charges before processing. Keep the client connected until it reports the final result.

## Reference matches

| Match key | Exercise | Expected evidence |
|---|---|---|
| `2026cur_qm8` | First baseline, auto paths, identity | Five hand tracks. Team 9066 has no hand track. Look for stable identities across the hub. |
| `2026cur_qm11` | Same-colour convergence and printed numbers | Visual inspection only. Check 3181 and 2992 near the hub and watch for a false 1477 on field equipment. |
| `2026casnd_qm14` | Different venue, main and corner calibration | Six hand tracks. Check position errors near the ends. |
| `2026hop_qm45` | Camera geometry and fusion | Six hand tracks. Watch for duplicate robots on camera handoffs. |
| `2025hop_qm2` | Season-specific geometry | Six hand tracks. Verify the REEFSCAPE layout and auto timing. |

The [hand labels](../data/eval/ground_truth/) are included. Videos are local. Prepare checks `data/test_footage/`, `data/videos/` and `data/prior_years/` for a match-key MP4, then uses the first YouTube video on TBA. For a local recording use `./parallax dev prepare 2026cur_qm8 --video /path/to/recording.mp4`. It checks the first frame and copies the file to `data/videos/2026cur_qm8.mp4` without replacing existing footage. Use the full broadcast with countdown, correct roster and matching event. Each event needs its own calibration.

## Accuracy

[Whole-match paths](whole-match-jobs.md) drive scoring and exports by default. Compare the detector with SAM 3 on the same footage or render masks on a saved replay.

[Validate whole-match paths offline](whole-match-validation.md) across events using saved captures, existing labels and blind spot checks.

For a configuration experiment, choose one variable. For example, on a Balanced baseline this changes the tracking rate from 10 to 5 fps.

```bash
./parallax dev run 2026cur_qm8 --name candidate --config-json '{"sam3_track_fps":5}'
./parallax dev compare baseline candidate
./parallax dev evaluate --name candidate --json
```

For a code change, restart the scorer after changing the code and keep the settings fixed. Use unique names for repeats. A run writes `.parallax-dev/runs/<name>/input.json` with the client revision, source fingerprint and resolved settings. The adjacent `job.json` has progress, ID, timings and result status. These are private working files. Record any uncommitted changes separately.

Comparison scores both replays and reports **candidate minus baseline**. It checks the match, recording, roster, main calibration and auto-only scope. Verify corner alignment, reader endpoint, machine load and model versions separately.

Named runs reject incomplete replays, tracker fallback and failed final reads. For diagnostics, `./parallax dev evaluate --replay ID` scores an existing replay as recorded and warns about failures in its summary. Older replays may lack this information. Check the job log before trusting their scores.

- Higher coverage and correct-label fractions are better. Lower wrong-label fraction, mean position error in metres, misidentified seconds and elapsed seconds are better. Fractions in JSON and comparison tables run from 0 to 1. The human-readable evaluation shows percentages.
- Check the number of processed visible samples. Unprocessed times are excluded. A shorter range can inflate the rates. Identical footage uses fingerprint alignment. Other downloads need autonomous start times in both sources.
- The published [four-match results](../README.md#results-so-far) provide context. Compare with your own baseline. Repeat both variants at least twice on each labelled match before proposing a new default. Report each match and the variation. Inspect individual tracks when an aggregate improves at one robot's expense.

## Troubleshooting

| Symptom | First check |
|---|---|
| Missing model, tiny weights | Run `./parallax install --dry-run` and check Git LFS files. Use the [weight inventory](installation.md#model-weights). |
| GPU or import failure | Use `./parallax doctor --models --json` in the chosen runtime. Check the failing backend, available memory and wheel source. For Compose check [device access](../deploy/docker/README.md#gpu-access). |
| Cannot load the event or recording | Check the TBA read key, event key, Deno and FFmpeg. Try a local MP4. The event still supplies the roster. |
| Calibration never finishes | Check `/api/calibration/auto/status?event=2026cur`, then review the solve at `/calibrate`. Verify the camera crop and field season before adjusting tracking. |
| Reversed numbers or corners that changed ends | Check [camera orientation](#camera-orientation) and the per-match calibration previews. |
| Job completed unusually fast | Look for Kalman fallback, selective fallback or propagation errors in `web/logs/`. Check `summary.tracking_backend_used` and `summary.timings` in `web/replays/<id>/meta.json`. The default detector run has `detector_tracking` timing and no SAM propagation. Verify `summary.path_source` is `whole_match`. |
| Missing or stale team numbers | Check the roster and `summary.window_labels` for `aborted`, `request_errors` and `lineup_failed`. PARSeq reads digits locally. Lineup matching uses the configured judge. Check the [first-match guide](scouting.md#check-the-first-match). |
| No score | Verify the match has hand labels, a complete replay in `frc_scorer.db`, the matching source video and a usable time alignment. QM11 has no hand labels. |
| Job is slower than the benchmark | The [preset test](../benchmarks/README.md) covers a single synthetic view. Compare `wall_final_s` across real jobs. Check actual camera workers, CPU budget and reader scheduling. |

Launcher logs default to `~/.config/parallax/launcher.log`. Review only the needed portion and remove secrets before sharing. If the terminal disconnects, inspect `/api/job/active` and the job ID before starting another job.

## Camera orientation

At `/calibrate`, check the layout first. Draw one rectangle per camera and keep the scoreboard and sponsor graphics outside the views or mask them. The automatic layout names the lower panels by screen position. Manual crops can be in either order. Each camera has its own pixel origin, masks and calibration. Exclusion zones drawn on the field map apply to every camera in metres.

Parallax samples each local recording in both directions, independently per panel. It looks for known AprilTags. For a blurry 2026 main view it can also compare the patterns on both hubs. Two agreeing frames with no contrary reading are required. The correction affects decoded camera pixels and leaves the source file intact. A far-side camera can legitimately show Red on the left.

Check `summary.camera_orientation` in the replay metadata for the decision, method and vote counts. `unknown` and `conflict` keep the original view. A single remote preview cannot establish orientation. Use the local recording for calibration. If the feed changes within a recording or the layout includes two cameras in one crop, review the footage before trusting the solve.

When the two corners trade places, per-match calibration can transfer a previously calibrated view from the other panel if enough image features agree. It still checks the resulting pose and available tags. Check any older calibration made on reversed pixels and any later camera moves separately. A mirror correction alone cannot fix a changed lens or position.
