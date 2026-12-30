"""Compare the original and recovery renders after freezing the poses."""

import csv
import json
import os
from pathlib import Path

import numpy as np

from .holdout_data import OUT, TEST, recording
from .holdout_report import checks, stats
from .holdout_track import NAMES
from .recover_views import DEST
from .turn_evaluate import turn_errors
from .wireframe_refine import gaps

# Sample long additions in both views. They are navigation links, not labels.
EXAMPLES = {
    "sf13m1": [(5193, 1246, 1), (3197, 1481, 0), (6369, 3130, 1), (5907, 4389, 0)],
    "f1m1": [(5907, 221, 1), (6369, 2788, 2), (5907, 3000, 0), (166, 4450, 1)],
}


def returns(main):
    """Main detections after at least half a second off and 0.3s back on.

    Use the same input detections for both versions. Check 2 output frames
    after detection for readability, and start the latency clock at detection.
    """
    return sorted(
        (3 * b, j, b - a)
        for j in range(main.shape[1])
        for a, b in gaps(main[:, j])
        if b - a >= 5 and b + 3 < len(main) and main[b : b + 3, j].all()
    )


def delay(mask, frame, j):
    """Frames to the first reported front in the following second, capped at 30."""
    available = np.flatnonzero(mask[frame : frame + 30, j])
    return int(available[0]) if len(available) else 30


def annotations(m, events):
    with Path(__file__).with_name("recovery_checks.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["match"] == m]
    idx = np.linspace(0, len(events) - 1, len(rows), dtype=int)
    result = {}
    for event, row in zip(idx, rows, strict=True):
        i, j, _ = events[event]
        if TEST[m][j] != int(row["team"]) or i + 2 != int(row["frame_30hz"]):
            raise ValueError("Check grid has changed")
        result[i, j] = row["view_degrees"]
    return result


def compare(m):
    teams = TEST[m]
    _, cams = recording(m)
    views = []
    for root in [OUT, DEST]:
        with np.load(root / m / "bumper-poses.npz") as p:
            if int(p["start"]) != 360 or not np.array_equal(p["teams"], teams):
                raise ValueError("Unexpected roster or start")
            views.append(dict(p))
    base, now = views
    if base["visible"].shape != now["visible"].shape:
        raise ValueError("Timeline changed")
    inputs = np.load(OUT / m / "coarse.npz")
    events = returns(inputs["valid"][:-1, :, 0])
    marks = annotations(m, events)
    labels = np.array(
        [[teams[j], 0, i + 2, int(a)] for (i, j), a in marks.items() if a != "-"]
    )
    bearing = np.load(OUT / m / "dense.npz")["bearing"]
    summaries = []
    event_rows = []
    for i, j, gap in events:
        event_rows.append(
            {
                "match": NAMES[m],
                "team": teams[j],
                "return_frame": int(i),
                "seconds": round(i / 30, 3),
                "gap_seconds": round(gap / 10, 1),
                "view_deg_plus_2": marks.get((i, j), ""),
            }
        )
    errors = []
    heading = []
    for name, pose in zip(["before", "after"], views, strict=True):
        seen = pose["visible"].any(2)
        active = seen & pose["directed"]
        heading.append(active)
        main = pose["visible"][:, :, 0] & pose["directed"]
        delta = np.array([delay(main, i, j) for i, j, _ in events])
        e = turn_errors(pose, bearing, labels, teams=teams, main=cams[0])
        errors.append(e)
        fixed = turn_errors(pose, bearing, checks(m), teams=teams, main=cams[0])
        error_table = {
            (frame - 2, teams.index(t)): round(float(v), 1)
            for (t, _, frame, _), v in zip(labels, e, strict=True)
            if np.isfinite(v)
        }
        for row, (i, j, _), d in zip(event_rows, events, delta, strict=True):
            row[name + "_wait_frames_capped_30"] = int(d)
            row[name + "_error_deg_plus_2"] = error_table.get((i, j), "")
        long_gaps = sum(
            int(b - a >= 15) for j in range(6) for a, b in gaps(active[:, j])
        )
        summaries.append(
            {
                "headings": int(active.sum()),
                "total": int(active.size),
                "outlines": int(seen.sum()),
                "coverage": round(100 * active.mean(), 1),
                "immediate": int((delta == 0).sum()),
                "within_200ms": int((delta <= 6).sum()),
                "events": len(events),
                "long_gaps": long_gaps,
                "mean_capped_ms": round(1000 * delta.mean() / 30, 1),
                "readable": stats(e),
                "regular": stats(fixed),
            }
        )
    lost = heading[0] & ~heading[1]
    if lost.any():
        raise ValueError("Formerly available heading missing")
    extra = heading[1] & ~heading[0]
    examples = []

    def cue(t, i, c, kind, err=None):
        j = teams.index(t)
        if not now["visible"][i, j, c] or not now["directed"][i, j]:
            raise ValueError("Missing cue")
        ring = now["rings"][i, j, c, 0] / 8
        examples.append(
            {
                "team": int(t),
                "frame": int(i),
                "panel": c,
                "kind": kind,
                "error": err,
                "x": round(float(ring[:, 0].mean()) / 19.2, 2),
                "y": round(float(ring[:, 1].min()) / 10.8, 2),
            }
        )

    for t, i, c in EXAMPLES[m]:
        if not extra[i, teams.index(t)]:
            raise ValueError("Example is no longer new")
        cue(t, i, c, "gap")
    new_readable = ~np.isfinite(errors[0]) & np.isfinite(errors[1])
    for (team, _, i, _), e in zip(
        labels[new_readable], errors[1][new_readable], strict=True
    ):
        cue(team, i, 0, "return", round(float(e), 1))
    filename = f"Curie-{NAMES[m]}-4-Wireframe"
    summary = {
        "name": NAMES[m],
        "files": [filename + ".mp4", filename + "-Recovery.mp4"],
        "versions": summaries,
        "cues": examples,
        "extra": int(extra.sum()),
        "corner_only": int((extra & ~now["visible"][:, :, 0]).sum()),
        "new_checks": stats(errors[1][new_readable]),
        "changed_correctness": int(
            np.sum(np.isfinite(errors[0]) & ((errors[0] < 45) != (errors[1] < 45)))
        ),
    }
    return summary, event_rows


def main():
    os.umask(0o077)
    matches = []
    rows = []
    for m in TEST:
        result, events = compare(m)
        matches.append(result)
        rows.extend(events)
        print(m, {k: v for k, v in result.items() if k not in ("cues", "files")})
    with (DEST / "Curie-Recovery-Checks.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    data = json.dumps(matches, allow_nan=False)
    (DEST / "results.json").write_text(data)
    player = Path(__file__).with_name("recovery_player.html")
    if player.exists():
        (DEST / "Curie-Recovery.html").write_text(
            player.read_text().replace("__MATCHES__", data)
        )


if __name__ == "__main__":
    main()
