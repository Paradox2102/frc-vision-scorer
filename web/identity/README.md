# Native identity stage

The host calls `identity.run` on a completed replay, passing the worker,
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
