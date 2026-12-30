"""Score the held-out #4 wireframes. Only this step reads the evaluation labels."""

import csv
import json
import os
from pathlib import Path

import numpy as np

from .curie_track import summarize
from .holdout_data import OUT, TEST, recording
from .holdout_track import NAMES
from .turn_evaluate import turn_errors

# Hand-reviewed excerpts from high optical-flow intervals, in output frames.
# These are navigation aids only. They are separate from the fixed scoring grid.
TURNS = {
    "sf13m1": [(5193, 798), (3197, 829), (5907, 1795), (7028, 3658), (6369, 4221)],
    "f1m1": [(5907, 870), (6369, 1631), (6800, 2405), (8613, 2868)],
}


def marker(p, i, j):
    if not p["visible"][i, j, 0]:
        return None
    edge = p["rings"][i, j, 0, 0] / 8
    return [round(float(edge[:, 0].mean())), round(float(edge[:, 1].min()))]


def checks(m):
    with Path(__file__).with_name("holdout_checks.csv").open() as f:
        return np.array(
            [
                [int(r["team"]), 0, int(r["seconds"]) * 30, int(r["view_degrees"])]
                for r in csv.DictReader(f)
                if r["match"] == m
            ]
        )


def stats(err):
    return summarize(np.column_stack([np.zeros((len(err), 2)), err]))


def evaluate(m):
    folder = OUT / m
    _, cams = recording(m)
    bearing = np.load(folder / "dense.npz")["bearing"]
    labels = checks(m)
    print(m)
    results = {}
    for name in ("prior", "bumper-poses"):
        with np.load(folder / f"{name}.npz") as z:
            p = dict(z)
        if not np.array_equal(p["teams"], TEST[m]) or int(p["start"]) != 360:
            raise ValueError("Mismatch")
        e = turn_errors(p, bearing, labels, teams=TEST[m], main=cams[0])
        results[name] = stats(e)
        print(name, results[name])
    seen = p["visible"].any(2)
    heading = seen & p["directed"]
    print(
        "Visible",
        seen.sum(),
        "headings",
        heading.sum(),
        "possible",
        heading.size,
        "panels",
        p["visible"].sum((0, 1)),
    )
    rows = []
    for j, team in enumerate(TEST[m]):
        part = e[labels[:, 0] == team]
        item = stats(part)
        print(team, round(heading[:, j].mean() * 100, 1), item)
        rows.append(
            dict(
                team=team,
                color="blue" if j < 3 else "red",
                coverage=round(100 * heading[:, j].mean(), 1),
                **item,
            )
        )
    observations = []
    for (team, _, i, angle), err in zip(labels, e, strict=True):
        j = TEST[m].index(team)
        observations.append(
            {
                "marker": marker(p, i, j),
                "team": int(team),
                "seconds": int(i // 30),
                "estimate": int(angle),
                "error": None if not np.isfinite(err) else round(float(err), 1),
            }
        )
    turns = []
    for team, center in TURNS[m]:
        j = TEST[m].index(team)
        start = center - 18
        turns.append(
            {
                "team": team,
                "start": start,
                "points": [marker(p, i, j) for i in range(start, center + 19)],
            }
        )
    return dict(
        turns=turns,
        name=NAMES[m],
        file=f"Curie-{NAMES[m]}-4-Wireframe.mp4",
        teams=rows,
        observations=observations,
        outline_count=int(seen.sum()),
        heading_count=int(heading.sum()),
        total=int(heading.size),
        **results,
    )


def main():
    os.umask(0o077)
    results = [evaluate(m) for m in TEST]
    (OUT / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    with (OUT / "Curie-heading-checks.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "match",
                "clip_s",
                "team",
                "visual_camera_deg",
                "projected_absolute_error_deg",
            ]
        )
        for row in results:
            for x in row["observations"]:
                w.writerow(
                    [row["name"], x["seconds"], x["team"], x["estimate"], x["error"]]
                )
    template = Path(__file__).with_name("holdout_player.html")
    if template.exists():
        (OUT / "Curie-Playoffs.html").write_text(
            template.read_text().replace(
                "__MATCHES__", json.dumps(results, allow_nan=False)
            )
        )


if __name__ == "__main__":
    main()
