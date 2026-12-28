# Native identity stage

## Live reads

The host reads the prompt frame from the main camera, filters people, masks
and illegible bumper bands, then uses the live scheduler as tracking advances.
The scheduler uses source video time by default. It prioritizes reattachments,
low association margins, divergent appearance and roster conflicts. Confirmed
labels remain eligible for audits and the periodic census. Only one batch can
be in flight. The host drains it before committing the final labels.

For `team_reader=jev` the native host sends image and choice requests to the
configured judge. Cloudflare Clef accepts up to four fresh frames per identity
when `clef_multiframe` is enabled. Clef and Jev stop requesting on a quota or
authorization failure. Neither starts a fallback model. Local Qwen generation
and the EasyOCR step of the DeepSeek reader use a separate tensor worker.
The vLLM reader can wake the configured server or use local Qwen if startup
fails. The Blood host decodes every reply, including tentative reads and the
runner-up option, then resolves duplicate claims and checks vote gates.

The source-frame detector archive lives in `web/uploads/detections_<id>.jsonl`.
The `det_gated_vlm_reads` setting gates the early OCR pass only. It rejects
unmatched boxes on sampled frames and allows reads where there is no recent
detector sample. Optional equipment adjudication records diagnostics only.
Enable `hardneg_mine` to save up to 200 hard-negative frames with annotations
and manifests under `web/uploads/hard_negatives_<id>`.

## Replay labels

The host calls `identity.run_with_session` on a completed replay, passing the worker,
source video, prepared camera views, roster, job settings, source FPS, database
path and job ID. Merge the returned fields into the replay summary. The stage
updates the frame and event rows and writes the segmented labels to SQLite.
Canonical identity IDs and whole-match team scores remain the host's
responsibility. Use `identity.label_share` with the whole-match vote map.

The source pass gathers at most four samples per window. The Blood reader
filters candidate bumpers, crops the original field, applies deinterlacing and
combines the digit probabilities returned by `inference`. The model worker
runs the detector and PARSeq. A student-only pass still uses the lineup judge
for unresolved windows when at least two reference rows exist.

The judge runs on loopback by default. An explicitly empty `JEV_URL` selects
the hosted reader, which needs `JEV_TYPESAFE_API_TOKEN` and may incur charges.
Requests use curl with JSON over stdin. The token is supplied to the remote
client through its environment. Errors omit response bodies. Only a local
judge started for this job is stopped on exit. Existing servers remain owned
by their caller.

A failed digit stage leaves tracker labels intact. A failed lineup preserves
the digit labels. The final `label_fill` pass also works independently with
prior segments. When enabled, live event anchors are stored under
`data/event_anchors/live`. A cached digit pass needs matching reader, model,
roster, sample frames, request sequence and deinterlace setting.

Run `blood test identity --engine native` from `web`. The tests do not invoke
a model service or a hosted reader.
