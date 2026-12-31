"""2025 matches for the layered replay page: the same clean video as replay_page, with corals, algae, floor pieces and climbs.

    python -m scripts.onepass.replay_2025 OUT_DIR ROOT RUNS MATCH=slug:"Title"[:seconds] [...] [--keep-video]

ROOT from prepare_2025, RUNS from reefscape_run. OUT_DIR gets field-2025.json, field-2025.jpg, and per match slug.json and slug-N.mp4.
"""

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.onepass.replay_page import film, listed
from web.field.onepass.layers import flat_map, flowing, ints, lens, said

LEVELS = ("L1", "L2", "L3", "L4")
SHORTEST = {"reef": 0.3, "coral_station": 0.6, "barge": 0.6, "processor": 0.3, "perimeter": 0.6, "tape": 0.2, "floor": 0.3, "other": 0.3}
HUMAN = -2  # who threw it: a person behind the wall


def paths(result, fps, roster):
    """times, and per team a smoothed track with the moments a camera saw the robot."""
    frames = result["frames"]
    times = np.array([f["frame_num"] for f in frames]) / fps
    out = {}
    for side, team in roster:
        track, seen, none = np.full((len(times), 2), np.nan), np.zeros(len(times), bool), np.full(len(times), np.nan)
        for i, f in enumerate(frames):
            for r in f["robots"]:
                if str(r["team_number"]) == team:
                    track[i], seen[i] = r["field_pos"][:2], r["state"] == "visible"
        out[team] = side, *flowing(times, track, seen, none, np.zeros(len(times)))[:2]
    return times, out


def packed(tracks, crops, first, step, *, shortest=4, sure=0.45):
    """Followed algae as small whole numbers: [view, first tick, [ticks since the last one], [x], [y], [half size]] in broadcast pixels."""
    out, views = [], list(crops)
    for t in tracks:
        if len(t["frames"]) < shortest or float(np.median(t["conf"])) < sure:
            continue
        x0, y0 = crops[t["view"]][:2]
        b, ticks = np.asarray(t["boxes"], float), np.round((np.asarray(t["frames"]) - first) / step).astype(int)
        size = (b[:, 2:] - b[:, :2]).mean(1) / 2
        out.append([views.index(t["view"]), int(ticks[0]), np.diff(ticks, prepend=ticks[0]).tolist(), np.round((b[:, 0] + b[:, 2]) / 2 + x0).astype(int).tolist(),
                    np.round((b[:, 1] + b[:, 3]) / 2 + y0).astype(int).tolist(), np.round(size).astype(int).tolist()])
    return out


def who(index, name):
    return HUMAN if name == "human player" else index.get(name, -1)


def geometry(d, cal):
    match, end, fps = d["match"], d["end"], d["match"]["fps"]
    roster = [(side, str(t)) for side in ("blue", "red") for t in match[side]]
    times, moved = paths(d["robots"], fps, roster)
    index = {t: i for i, (_, t) in enumerate(roster)}
    change, late = match["corners_until"] / fps, end - 18.5
    cams = {}
    for name, c in cal["cameras"].items():
        if c["status"] == "ready" and c.get("calibration"):
            cams[name] = {**lens(c["calibration"]), **({} if name == "main" else {"to": round(change, 2)} if name.startswith("corner") else {"from": round(late, 2)})}
    teams = [{"team": t, "side": side, "x": ints(track[:, 0], 1000), "y": ints(track[:, 1], 1000), "seen": seen.astype(int).tolist()} for t, (side, track, seen) in moved.items()]
    corals = [[round(c["t"] + end, 2), side[0], LEVELS.index(c["level"]) + 1, c["branch"], who(index, c["by"]), {"confident": 2, "guess": 1}.get(c["status"], 0), int(c["exact"])]
              for side, rows in d["corals"].items() for c in rows]
    corals += [[round(c["t"] + end, 2), c["side"][0], 1, "", who(index, c["by"]), 1, 1] for c in d["trough"]]  # the trough's names were never checked
    algae = [[round(a["t"], 2), a["side"][0], a["where"][0], who(index, a["by"]), round(a["entered"], 2)] for a in d["algae"]]
    ground = [[o["kind"][0], *(round(float(v), 2) for v in o["spot"]), round(o["start"], 2), round(o["stop"], 2), index.get(o.get("by"), -1)] for kind in d["ground"].values() for o in kind]
    ends = [[index[r["team"]], r["answer"], {"DeepCage": "deep", "ShallowCage": "shallow"}.get(r["official"], ""), None if (s := r["since"] if r["since"] is not None else r["lifted"]) is None else round(s + end, 2), int(bool(r.get("heard")))]
            for r in d["climbs"]]
    step = max(1, round(fps / 10))
    crops = {n: c["crop"] for n, c in cams.items()}
    return {"season": 2025, "times": np.round(times, 3).tolist(), "buzzer": round(end, 2), "cams": cams, "teams": teams, "corals": sorted(corals), "algae": sorted(algae), "ground": ground, **(said(d["heard"], [t for _, t in roster]) if d.get("heard") else {}),
            "followed": packed([t for t in d["loose"] if t["view"] in crops], crops, d["robots"]["frames"][0]["frame_num"], step), "ends": ends}


def places(layout, out):
    """field-2025.json: CAD edges, the tube of a coral on every branch, nets and processors."""
    from web.field import algae_geometry as G
    from web.field.field_model import FieldModel
    from web.field.reef_geometry import CORAL_LEN_M, coral_slots
    from web.field.season import wireframe_for

    fm = FieldModel.load(layout)
    edges = {name: [np.round(np.ravel(e), 3).tolist() for e in rows if np.linalg.norm(np.subtract(e[3:], e[:3])) >= SHORTEST.get(name, 0.3)] for name, rows in (wireframe_for(fm) or {}).items()}
    tubes = {}
    for s in coral_slots(fm):
        half = s.coral_axis() * CORAL_LEN_M / 2
        tubes[f"{s.alliance[0]}{LEVELS.index(s.level) + 1}{s.branch}"] = np.round(np.r_[s.coral_center() - half, s.coral_center() + half, s.normal[:2]], 3).tolist()
    nets = {side[0]: [round(float(np.mean(z.x_bounds)), 2), round(float(np.mean(z.y_bounds)), 2), z.z_rim] for side, z in G.barge_net_zones(fm).items()}
    doors = {side[0]: [round(float(z.tag_center[0]), 2), round(float(z.opening_corners[0][1]), 2), 0.5] for side, z in G.processor_zones(fm).items()}
    people = {side[0]: np.round(z.hp_origin_xy, 2).tolist() for side, z in G.barge_net_zones(fm).items()}
    reefs = {side[0]: np.round(c, 3).tolist() for side, c in G.reef_centers(fm).items()}
    doc = {"length": fm.length_m, "width": fm.width_m, "map": flat_map(fm.season, out, name="field-2025.jpg"), "edges": edges, "tubes": tubes, "nets": nets, "doors": doors, "people": people, "reefs": reefs}
    (out / "field-2025.json").write_text(json.dumps(doc, separators=(",", ":")))
    print("field-2025.json", f"{(out / 'field-2025.json').stat().st_size / 1e3:.0f} KB", {k: len(v) for k, v in edges.items()})


def main():
    from web.field.season import season_for_event

    args = [a for a in sys.argv[1:] if a != "--keep-video"]
    out, root, runs = (Path(a) for a in args[:3])
    out.mkdir(parents=True, exist_ok=True)
    for spec in args[3:]:
        key, _, rest = spec.partition("=")
        slug, title, *took = rest.split(":")
        with (runs / f"{key}.pkl").open("rb") as f:
            d = pickle.load(f)
        doc, fps, video = geometry(d, json.loads((root / "cal" / f"{key}.json").read_text())), d["match"]["fps"], Path(d["match"]["video"])
        if "--keep-video" in sys.argv:
            old = json.loads((out / f"{slug}.json").read_text())
            parts, rate = old["parts"], old["fps"]
        else:
            parts, rate = film(SimpleNamespace(fps=fps, times=np.array(doc["times"]), video=video, source=video), out, slug)
        seconds = float(took[0]) if took else None
        (out / f"{slug}.json").write_text(json.dumps({"slug": slug, "title": title, "key": key, "fps": round(rate, 4), "parts": parts, "seconds": seconds, **doc}, separators=(",", ":")))
        listed(out, {"slug": slug, "title": title, "key": key, "season": 2025, "seconds": seconds})
        print(slug, f"{(out / f'{slug}.json').stat().st_size / 1e3:.0f} KB", {k: len(doc[k]) for k in ("corals", "algae", "ground", "followed")})
        places(season_for_event(key.split("_")[0]).tag_layout, out)


if __name__ == "__main__":
    main()
