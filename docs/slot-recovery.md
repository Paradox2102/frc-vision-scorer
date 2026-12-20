# Recovering a missing teammate and its number

20 December 2026 · [Experiments](experiments.md) · [Settings](settings.md)

**Keep det_v5 and the existing defaults.** Recovery and consistent naming together improved correct identity on all four broadcasts. One simulation lost 0.08 percentage points, and simulated autonomous identity fell by 0.80 points on average. Test on unseen events before changing defaults.

## What changed

On San Diego QM14, observations near 2984 reached camera fusion throughout two gaps. In one gap two detections claimed the same slot. In the other, a stale slot continued predicting a position elsewhere. On Hopper QM45, 2102 could remain visible to the detector while receiving no slot.

* `color_slot_recovery=true` lets a persistent third main-camera observation reclaim a stale slot before colourless observations are matched. It requires two distinct matches on the same alliance, a stable third track for 0.3 seconds and at least 0.6 seconds of missed updates. It starts a new segment. The default is off.
* `label_fill=consistent` checks the whole frame before reusing a number. It can extend a single-team run by up to one second at either end if at least four original labels agree on team and alliance. It only extends to visible rows of the same alliance. The default remains `bracketed`.

Use fresh run names on a development scorer with the same camera and reader settings.

```bash
./parallax dev run 2026hop_qm45 --name control --config-json '{"color_slot_recovery":false,"label_fill":"bracketed"}'
./parallax dev run 2026hop_qm45 --name recovery --config-json '{"color_slot_recovery":true,"label_fill":"bracketed"}'
./parallax dev run 2026hop_qm45 --name both --config-json '{"color_slot_recovery":true,"label_fill":"consistent"}'
```

## Results

Each match counts equally. Score processed, visible reference samples every 0.25 s with a one-to-one assignment within 1 m. Tracked, right and wrong all use every processed visible reference sample as the denominator. The difference between tracked and the two naming scores is unnamed coverage. Each match's runs used the same RTX 5090 host, main detector, calibration, SAM 3 at 10 Hz, corner cameras and local reader. Times include final labels.

| Footage | Change | Tracked | Right | Wrong | Auto right | Mean time |
|---|---|---:|---:|---:|---:|---:|
| Four broadcasts | Stock | 90.27% | 78.80% | 1.55% | 83.60% | 10:30 |
| Four broadcasts | Recovery | 90.98% | 79.18% | 1.59% | 84.63% | 10:32 |
| Four broadcasts | Both | 90.62% | 80.67% | 1.40% | 85.24% | 10:19 |
| Two simulations | Stock | 84.40% | 74.33% | 1.65% | 65.20% | 10:37 |
| Two simulations | Recovery | 84.58% | 73.89% | 1.66% | 65.09% | 10:42 |
| Two simulations | Both | 84.62% | 74.61% | 1.65% | 64.40% | 10:48 |

| Match | Right, stock → both | Wrong, stock → both |
|---|---:|---:|
| 2025hop_qm2 | 82.20 → 84.02% | 0.74 → 0.47% |
| 2026casnd_qm14 | 94.63 → 95.86% | 0.12 → 0.15% |
| 2026cur_qm8 | 69.34 → 71.22% | 2.33 → 2.56% |
| 2026hop_qm45 | 69.03 → 71.59% | 3.00 → 2.42% |
| 2026rig37_qm37 | 72.49 → 72.41% | 1.76 → 1.73% |
| 2026rig63_qm63 | 76.17 → 76.80% | 1.53 → 1.56% |

For 2102, correct samples rose from 178 to 268 out of 546. Wrong samples fell from 41 to 22. On the four fixed recovery-only runs, replaying the naming change alone added 125 right and removed 30 wrong. Naming cannot change positions. Differences in tracking between the fresh recovery and combined runs illustrate run variation.

## Offline checks

* **Appearance.** Compare unnamed main-view crops with confirmed S4 examples elsewhere in the match. At similarity 0.70 and margin 0.15 require three agreeing local votes and suppress votes near duplicate slots or implausible jumps. On the combined runs this added 90 correct real samples and six simulated ones, without additional wrong samples. Correct identity reached 81.34% and 74.69%. The guard was developed after a simulated identity mix-up. Offline embedding time is excluded above.
* **Curie QM8 camera.** Fit early tag medians with later decoded tag IDs excluded. On 24 later observations across three tags, corner RMS fell from 1.839 to 0.771 px. Correct identity with both changes was 73.45% versus 71.22% and 72.16% on original-camera controls. Auto right fell from 83.96% to 83.21%. This is a single-event result. The tool writes a candidate only to a new file specified by the caller.
* **Position audit.** The existing 0.35 m output correction reduced signed field y bias on matched Q8 positions from −0.372 m to −0.061 m. Among missed visible positions on the four recordings, straight-line estimates landed within 1 m on 81 of 83 samples across gaps up to two seconds and 13 of 74 across gaps longer than six through twelve seconds. Keep estimates separate from measured output.

Run one job at a time with `TRACKER_TRACE=1` set on the scorer. After final labels, collect its `input.json`, replay `meta.json` and the matching `/tmp/frc-tracker-trace.json` as `trace.json` in a private run folder before another job overwrites the trace. The appearance check requires a trace with main-camera boxes and local S4 weights. Use the exact source video. For simulated ground truth use `--reference` for tracker replay and `--gt-dir` for appearance or path audits.

```bash
python -m scripts.det_v5.replay_recovery "$RUN"
python -m scripts.det_v5.appearance_replay "$RUN" "$VIDEO"
python -m scripts.det_v5.path_audit "$MATCH" "$RUN/meta.json" "$VIDEO"
python -m scripts.det_v5.tag_refit "$CURIE_CAL" "$Q8_VIDEO" --candidate "$SCRATCH/q8.json"
```
