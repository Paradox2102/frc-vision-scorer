# Native scouting reports

The host invokes `insights.handle(request)` in process. The package also
has a CLI that reads one trusted request from standard input and writes the
JSON response body. Build and test from the Blood workspace.

```sh
cd web
blood test insights
blood build insights.main -o ../.parallax-dev/reports
cd ..
.parallax-dev/reports < request.json
```

Run the binary from the repository root so versioned camera files, team
reference data and replay sidecars resolve to the same files as the host.
The host supplies event and replay records from its database. Never map
a client-provided filesystem path to a source. Here is a synthetic request
showing the shape of a single match.

```json
{
  "operation": "metric",
  "metric": "movement",
  "event_key": "2026sample",
  "year": 2026,
  "generated_at": "2026-01-01T00:00:00+00:00",
  "query": {"exclude_dead": "yes"},
  "sources": [{
    "match_key": "2026sample_qm1",
    "id": "demo",
    "meta_path": "web/replays/demo/meta.json",
    "lineup": {"red": [1,2,3], "blue": [4,5,6]}
  }]
}
```

| Operation | Output |
| --- | --- |
| `teams` | Number of matches and labelled matches per team |
| `metrics` | Season catalog, sources and skipped matches |
| `metric` | Versioned metric envelope with optional `team` and parameter overrides |
| `compute` | Raw metric body for reference comparisons |
| `match` | Match export for `match_key`, with optional `team` |
| `export` | All season reports and match exports. Set query `paths` to `false` to omit paths and skip the draw logs |
| `fuel` | Per-frame floor playback and pickups for `match_key` |

The host supplies the generation timestamp, selected video path, lineup,
station numbers, autonomous hub totals, YouTube key and identity segments
where available. An existing local video is probed with ffprobe. With no
available video, the countdown supplies the frame rate. The exported
timeline also reads the job's cached clock scans. The optional draw log
supplies per-slot camera masks. The versioned camera details and image
geometry use the workspace's vision package. The replay height writer
accepts final labelled frames and a closed draw log.

Floor reports and playback consume the original JSON or gzip documents.
The native implementation computes grids in memory and does not require
NumPy cache files. Peak and burst windows use individual ball observations
when precalculated windows are absent. Camera pose and raw observations are
needed to derive missing shooter stream geometry. Existing auxiliary model
outputs (announcer transcripts, detections and launches) are consumed as
data. No Python interpreter or model import is used in this package.
