"""Join solved paths to the live evidence without reusing a live slot as a team."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import gzip
import json
from math import dist
from pathlib import Path

from web.hud_draw import slot_id_from_label, slot_label
from web.scouting.clock import MatchClock


@dataclass
class Delivery:
    frames: list
    events: list
    auto: dict
    segments: dict
    labels: list
    robots: list
    # Launch and ball observations are in the tracker's pre-centering coordinates.
    fuel_frames: list

    def review_crops(self, buckets):
        """Attach a crop only to the team using its live slot at capture time."""
        slots = {(f["frame_num"], r["tracking_slot"]): slot_id_from_label(r["slot"])
                 for f in self.frames for r in f["robots"] if r["tracking_slot"]}
        out = defaultdict(list)
        for crops in buckets.values():
            for crop in crops:
                sid = slots.get((crop.get("frame"), crop.get("tracking_slot")))
                if sid is not None:
                    out[sid].append(crop)
        return {s: sorted(cs, key=lambda c: -c["quality"])[:3] for s, cs in out.items()}


def _links(live, solved, update):
    """Prefer a unique detection binding. Match other nearby rows one-to-one."""
    bindings = update["det_to_slot"]
    counts = Counter(bindings.values())
    matches = {}
    used = set()
    for r in solved:
        source = r.get("source") or ""
        if source.startswith("fused/"):
            sid = bindings.get(source.split("/")[1])
            if sid is not None and counts[sid] == 1:
                matches[r["team_number"]] = slot_label(sid)
                used.add(slot_label(sid))
    candidates = sorted(
        (dist(old["field_pos"], r["field_pos"]), r["team_number"], slot)
        for r in solved if r["team_number"] not in matches
        for slot, old in live.items()
        if slot not in used and old.get("field_pos") and old["alliance"] == r["alliance"]
    )
    for distance, team, slot in candidates:
        if distance <= 0.6 and team not in matches and slot not in used:
            matches[team] = slot
            used.add(slot)
    return matches


def build(frames, events, paths, trace, roster, periods, fps):
    """Use the roster's station order for the six review slots across the replay."""
    teams = [team for side in ("blue", "red") for team in roster if roster[team] == side]
    names = {t: slot_label(i) for i, t in enumerate(teams)}
    clock = MatchClock(periods)
    auto, segments = defaultdict(list), defaultdict(list)
    output, fuel = [], []
    last, last_seen = {}, {}
    for index, (frame, path, update) in enumerate(zip(frames, paths, trace, strict=True)):
        fn = frame["frame_num"]
        if fn != path["frame_num"] or fn != update["frame"]:
            raise ValueError("Whole-match delivery clocks disagree")
        at = clock.at(fn)
        live = {r["slot"]: r for r in frame["robots"]}
        # Motion predictions are for paths only. They cannot claim a live slot,
        # a review crop, a scoring event or a ball from a measured robot.
        # In paths-only refinement, use the pre-refinement coordinates for
        # both nearest-slot matching and non-fused shooter anchors.
        evidence = [
            dict(r, field_pos=r["attribution_field_pos"]) if "attribution_field_pos" in r else r
            for r in path["robots"] if r.get("source") != "motion_estimate"
        ]
        links = _links(live, evidence, update)
        rows, anchors = [], []
        for r in path["robots"]:
            team = r["team_number"]
            if roster.get(team) != r["alliance"] or last_seen.get(team) == index:
                raise ValueError("Invalid team in solved path")
            label = names[team]
            sid = slot_id_from_label(label)
            origin = links.get(team)
            old = live.get(origin, {})
            measured = r["state"] == "visible"
            row = dict(r, slot=label, path_segment=r["slot"], tracking_slot=origin,
                       confirmed=bool(measured and old.get("confirmed")
                                      and str(old.get("team_number")) == team),
                       tracker_prob=old.get("tracker_prob") if measured else None,
                       det_conf=old.get("det_conf") if measured else None)
            rows.append(row)
            pos = r.get("attribution_field_pos", r["field_pos"])
            if (r.get("source") or "").startswith("fused/"):
                pos = update["fused"][int(r["source"].split("/")[1])]["pos"]
            if r.get("source") != "motion_estimate":
                anchors.append(dict(field_pos=pos, team_number=team, alliance=r["alliance"]))
            if at and at[0] == "auto":
                auto[label].append(dict(frame_num=fn, timestamp=round(fn / fps, 4),
                                        field_pos=r["field_pos"], state=r["state"],
                                        det_conf=row["det_conf"], tracker_prob=row["tracker_prob"]))
            spans = segments[sid]
            if (last_seen.get(team) == index - 1 and last[team]["path_segment"] == r["slot"]
                    and last[team]["state"] == r["state"]):
                spans[-1]["end_frame"] = fn
                spans[-1]["confirmed"] &= row["confirmed"]
            else:
                spans.append(dict(start_frame=fn, end_frame=fn, team_number=team,
                                  source="whole_match" if measured else "whole_match_estimated",
                                  score=0.0, confirmed=row["confirmed"]))
            last[team], last_seen[team] = row, index
        output.append(dict(frame, robots=rows))
        fuel.append(dict(frame_num=fn, robots=anchors))

    final_events = []
    credit_at = defaultdict(list)
    for event in events:
        # The live scorer stamps processed indices. The recorder timestamps
        # events by source frame, including when the processing ranges skip a gap.
        i = event["frame_num"]
        f = output[i] if 0 <= i < len(output) else None
        slot = event.get("slot")
        row = next((r for r in f["robots"] if slot and r["tracking_slot"] == slot
                    and r["alliance"] == event["alliance"]), None) if f else None
        team = row["team_number"] if row else None
        if team:
            credit_at[i].append(team)
        final_events.append(dict(event, frame_num=f["frame_num"] if f else i,
                                 processed_frame=i, slot=row["slot"] if row else None,
                                 team_number=team, robot_label=team or "Unassigned"))

    credits = Counter()
    for i, frame in enumerate(output):
        credits.update(credit_at.get(i, ()))
        for row in frame["robots"]:
            row["scores"] = credits[row["team_number"]]

    labels, robots = [], []
    for sid, team in enumerate(teams):
        r = last.get(team, {})
        labels.append(dict(slot=sid, slot_label=names[team], team_number=r.get("team_number"),
                           label_share=None, runner_up_team=None, runner_up_share=None))
        robots.append(dict(id=sid, slot=names[team], slot_id=sid, alliance=roster[team],
                           team_number=r.get("team_number"), confirmed=r.get("confirmed", False),
                           position=r.get("field_pos"), scores=credits[team]))
    return Delivery(output, final_events, dict(auto), dict(segments), labels, robots, fuel)


def remap_draw(directory, frames):
    """Move recorded boxes and masks with their physical detections, atomically."""
    path = Path(directory) / "draw.jsonl.gz"
    if not path.exists():
        return
    tmp = path.with_suffix(".tmp")
    trails = defaultdict(lambda: deque(maxlen=16))
    try:
        with gzip.open(path, "rt") as src, gzip.open(tmp, "wt", compresslevel=1) as dst:
            for line in src:
                doc = json.loads(line)
                frame = frames[doc["i"]]
                if doc["frame_num"] != frame["frame_num"]:
                    raise ValueError("Draw list and replay frames disagree")
                rows = frame["robots"]
                links = {r["tracking_slot"]: r for r in rows if r["tracking_slot"]}

                def relabel(entries):
                    result = []
                    for e in entries:
                        r = links.get(e.get("slot"))
                        if r:
                            result.append(dict(e, slot=r["slot"], alliance=r["alliance"],
                                               slot_id=slot_id_from_label(r["slot"]), score=r["scores"]))
                        elif not e.get("slot"):
                            result.append(dict(e, live_text=""))
                    return result

                doc["main"] = relabel(doc.get("main") or [])
                doc["corners"] = {k: relabel(v) for k, v in (doc.get("corners") or {}).items()}
                doc["radar"] = []
                for r in rows:
                    trail = trails[r["path_segment"]]
                    trail.append(r["field_pos"])
                    doc["radar"].append(dict(slot=r["slot"], alliance=r["alliance"],
                                             pos=r["field_pos"], state=r["state"], trail=list(trail)))
                dst.write(json.dumps(doc, separators=(",", ":")) + "\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
