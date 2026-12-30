"""Read-only scouting comparison for saved subsequences-v1 receipts. No prediction or replay writes."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

from web.scouting import loader, motion, ratings
from web.scouting.clock import MatchClock
from web.scouting.geometry import field_dims
from web.scouting.metrics.movement import Movement
from web.scouting.model import TeamMatch

STAGES = [
    "initial",
    "stationary",
    "complementary",
    "localized",
    "reconstruction",
    "perspective",
    "pairing",
    "local-bumper",
    "rail",
    "guided",
    "barrier",
    "trajectories",
]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def verify_stage(folder, identity, inventory):
    state = read(folder / "receipt-stage.json")
    check(
        state["identity"] == identity and state["files"] == inventory(folder),
        "stale stage",
    )
    return state


def artifacts(home, validation, cfg, entry, pilot, matched_gt=None, clock_gt=None):
    # Lazy imports keep the synthetic smoke test independent of model packages.
    from scripts import whole_match_optimizer as opt

    batch, h = opt.batch, opt.h
    match = entry["match"]
    meta, manifest, video, info, _, files, prov = batch.inputs(
        entry, batch.source_revision()
    )
    labels = meta["summary"]["window_labels"]
    check(
        labels.get("windows")
        and not labels.get("deadline_partial")
        and not meta["summary"].get("stopped")
        and meta["summary"]["tracking_backend_used"] == "sam3"
        and not any(
            meta["summary"].get(key)
            for key in ("tracker_error", "sam3_error", "reader_error")
        )
        and not any(labels.get(key) for key in ("aborted", "request_errors", "error"))
        and not labels.get("student", {}).get("error"),
        "failed capture",
    )
    if pilot:
        old = read(
            Path(entry["run"]).parent / "review" / match / "solution/receipt.json"
        )["inputs"]
        check(
            all(old[k] == prov[k] for k in ("match", "job", "video"))
            and all(
                old["hashes"][k] == prov["hashes"][k]
                for k in ("meta", "job", "capture")
            ),
            "pilot source changed",
        )
        root = validation / "pilot"
        check(not read(root / "regression.json")["exceptions"], "failed pilot")
        folder = root / ("replay-" + match)
        state = verify_stage(folder, h.digest([cfg, opt.revision()]), opt.inventory)
        expected = Path(cfg["reference"]) / match / "paths.json"
        check(
            h.file_hash(expected) == cfg["artifacts"][str(expected)]
            and read(expected) == read(folder / match / "paths.json"),
            "pilot parity",
        )
    else:
        root = validation / "runs" / match
        stamp = read(root / "inputs.json")
        current = {
            "inputs": {
                "provenance": prov,
                "entry": entry,
                "recipe": 1,
                "pin": h.file_hash(home / "experimental-baseline.json"),
            },
            "code": opt.revision(),
            "models": {
                str(k): h.file_hash(k)
                for k in (
                    home / "localized-ft/candidate.pt",
                    opt.rail.WEIGHTS,
                    opt.BUMPER_WEIGHTS,
                    opt.MODELS / "s1_digits.pt",
                )
            },
        }
        identity = h.digest(opt.validated_inputs(current, stamp))
        for name in STAGES:
            folder = root / name
            state = verify_stage(folder, identity, opt.inventory)
            identity = h.digest(state)
    obj = read(folder / match / "paths.json")
    anchors = read(folder / match / "anchors.json")
    check(
        not opt.exceptions(obj, anchors, manifest["fps"]),
        "conflicting identity anchors",
    )
    roster = read(Path(entry["run"]).parent / (match + "-roster.json"))
    docs = None
    job = read(files["job"])
    diagnostic = None
    check(not (matched_gt and clock_gt), "choose one evaluation mode")
    if clock_gt and not pilot:
        check(
            job.get("status") == "done" and job.get("wall_final_s") is not None,
            "unfinished capture",
        )
        diagnostic = (
            [
                read(p)
                for p in sorted((clock_gt / match).glob("*.json"))
                if not p.name.startswith(".")
            ],
            info,
        )
    if matched_gt and not pilot:
        kind, docs = batch.truth(
            {"match": match, "gt_dir": matched_gt}, video, info, manifest["roster"]
        )
        check(
            kind == "human"
            and docs
            and job.get("status") == "done"
            and job.get("wall_final_s") is not None,
            "requires human truth and finalized capture",
        )
    return compare(
        match, meta, manifest, roster, obj, anchors, docs=docs, diagnostic=diagnostic
    ) | {
        "timing": {
            "first_label_s": None,
            "websocket_complete_s": job.get("wall_job_s"),
            "final_label_s": job.get("wall_final_s"),
        },
        "split": "pilot" if pilot else "holdout",
        "hashes": prov["hashes"],
        "video": prov["video"],
        "receipt": h.digest(state),
        "job": prov["job"],
    }


def validate(match, meta, manifest, roster, obj, anchors):
    check(match.startswith("2026"), "unsupported season")
    teams = {str(t): side for side in ("red", "blue") for t in roster[side]}
    check(
        len(teams) == 6
        and all(len(roster[s]) == 3 for s in ("red", "blue"))
        and all(t.isdigit() and str(int(t)) == t and int(t) > 0 for t in teams)
        and teams == manifest["roster"],
        "roster",
    )
    check(
        manifest["schema"] == "hindsight.capture.1"
        and manifest["match"] == match
        and obj["participation"]["version"] == 2
        and set(obj["participation"]["teams"]) == set(teams),
        "match or version",
    )
    step, fps = manifest["skip"], manifest["fps"]
    check(
        step > 0
        and fps > 0
        and math.isclose(obj["summary"]["fps"], fps / step, rel_tol=1e-10),
        "fps",
    )
    for k in ("periods", "processing_ranges"):
        check(
            obj["summary"][k] == meta["summary"][k] == manifest["summary"][k], "clock"
        )
    grid = [
        i
        for a, b in meta["summary"]["processing_ranges"]
        for i in range(a, b + 1, step)
    ]
    check(
        grid
        and grid == sorted(set(grid))
        and all([f["frame_num"] for f in doc["frames"]] == grid for doc in (obj, meta)),
        "frame alignment",
    )
    votes = defaultdict(set)
    for t, points in anchors.items():
        check(t in teams, "anchor team")
        for i, v in points.items():
            check(
                0 <= int(i) < len(grid)
                and v["frame"] == grid[int(i)]
                and 0.95 <= v["p"] <= 1
                and type(v["origin"]) is int
                and v["origin"] >= 0,
                "anchor timing or quality",
            )
            votes[v["frame"], "fused/" + str(v["origin"])].add(t)
    return teams, votes


def supported(md, obj, votes, teams, step, fps):
    """Only fill holes. Split support at every ambiguous observation, gap, slot change or jump."""
    stats = Counter()
    result = defaultdict(dict)
    runs = defaultdict(list)
    measured = defaultdict(dict)
    for t, tm in md.teams.items():
        for s in tm.samples:
            if s.evidence == "measured":
                measured[s.frame_num][str(t)] = (s.x, s.y)
    owner = defaultdict(set)
    for (n, source), labels in votes.items():
        for t in labels:
            owner[n, t].add(source)
    clock = MatchClock(md.periods)
    length, width = field_dims(md.year)
    for f in obj["frames"]:
        n = f["frame_num"]
        seen = set()
        rows = f["robots"]
        at = clock.at(n)
        if at is None:
            stats["outside_clock"] += len(rows)
            continue
        for r in rows:
            t, xy, src = r["team_number"], r["field_pos"], r["source"]
            check(
                t in teams and t not in seen and r["alliance"] == teams[t],
                "duplicate or mismatched team",
            )
            seen.add(t)
            check(
                len(xy) == 2
                and all(math.isfinite(v) for v in xy)
                and r["state"] in ("visible", "estimated"),
                "invalid position",
            )
            if r["state"] != "visible":
                stats["estimated"] += 1
                continue
            check(
                obj["participation"]["teams"][t]["state"] in ("moving", "stationary"),
                "unsupported participant",
            )
            if (
                not src
                or not src.startswith("fused/")
                or not (0 <= xy[0] <= length and 0 <= xy[1] <= width)
            ):
                stats["non_fused_or_outside"] += 1
                continue
            claims = votes.get((n, src), set())
            if (
                (claims and claims != {t})
                or (owner[n, t] and owner[n, t] != {src})
                or any(
                    other != t
                    and math.dist(xy, pos) < 0.85
                    or other == t
                    and math.dist(xy, pos) > 0.6
                    for other, pos in measured[n].items()
                )
                or any(
                    o is not r
                    and (o["source"] == src or math.dist(o["field_pos"], xy) < 0.85)
                    for o in rows
                )
            ):
                stats["conflict"] += 1
                continue
            slot = r["slot"]
            check(
                slot and len(slot.split("/")) >= 3 and slot.split("/")[-2] == t,
                "slot mismatch",
            )
            if runs[t]:
                prev, old, _ = runs[t][-1][-1]
            if (
                not runs[t]
                or prev + step != n
                or clock.at(prev)[0] != at[0]
                or old["slot"] != slot
                or math.dist(old["field_pos"], xy) > 6 * step / fps + 0.15
            ):
                runs[t].append([])
            runs[t][-1].append((n, r, claims == {t}))
    for t, groups in runs.items():
        for run in groups:
            keys = [n for n, _, anchor in run if anchor]
            for n, r, _ in run:
                if t in measured[n]:
                    stats["already_measured"] += 1
                elif not any(
                    a <= n <= b and b - a <= 1.2 * fps for a, b in pairwise(keys)
                ):
                    stats["no_bracket"] += 1
                else:
                    result[n][t] = dict(
                        r,
                        field_pos=list(map(float, r["field_pos"])),
                        slot=f"{run[0][0]}/{r['slot']}",
                    )
                    stats["bracketed"] += 1
    return result, stats


def summarize(md):
    metric = Movement().compute([md], {})["teams"]
    out = {}
    for t, data in metric.items():
        phases = ratings.card(md, int(t), {}, [], [])[:3]
        row = data["matches"][0]
        out[t] = {
            "counted": row["counted"],
            "evidence": row["evidence"],
            "moving_s": row.get("moving_s"),
            "stationary_s": row.get("stationary_s"),
            "phases": {
                p["key"]: {
                    "inactivity_conflict": p.get("inactivity_conflict"),
                    "performance": p["performance"]["value"],
                    "stability": p["stability"]["value"],
                    "observed_s": p["evidence"]["observed_s"],
                }
                for p in phases
            },
        }
    return out


def arm(md, meta, *, speed=False):
    """Keep the same frame grid and only rows eligible for the indicated measure."""
    robots = defaultdict(list)
    for team, tm in md.teams.items():
        if speed:
            tr = motion.Evidence(tm.samples, tm.alliance, md.year).track
            valid = {t for t, v in zip(tr.t, tr.speed) if math.isfinite(v)}
        for s in tm.samples:
            if s.evidence == "measured" and (not speed or s.t_match in valid):
                robots[s.frame_num].append(
                    {"slot": s.slot, "team_number": str(team), "field_pos": [s.x, s.y]}
                )
    return {
        "summary": meta["summary"],
        "frames": [
            {"frame_num": f["frame_num"], "robots": robots[f["frame_num"]]}
            for f in meta["frames"]
        ],
    }


def score_arms(match, meta, docs, roster, fp, fps, base, candidate=None, paths=None):
    """One-to-one spatial matches at visible reference samples. Never infer human labels."""
    from scripts import hindsight as h

    if candidate is not None:
        h.validate_source(meta, fps, fp, docs)
    return _score_samples(match, meta, docs, roster, fp, fps, base, candidate, paths)


def _clock_only(match, meta, docs, teams, info, manifest):
    """Accept only one other human recording with an identical, unshifted clock."""
    from scripts import hindsight as h
    from web.field import ground_truth as truth
    from web.field import gt_scoring as gt

    fp, fps = manifest["fingerprint"], manifest["fps"]
    check(fp and info["fingerprint"] == fp and info["fps"] == fps, "capture identity")
    check(
        docs and len({d["team"] for d in docs}) == len(docs),
        "missing or duplicate tracks",
    )
    check(len({d["video"]["fingerprint"] for d in docs}) == 1, "mixed sources")
    rt = gt.replay_from_meta(meta, src_fps=fps, fingerprint=fp)
    for doc in docs:
        truth.validate_gt(doc)
        v = doc["video"]
        check(
            v["fingerprint"] != fp
            and doc["match_key"] == match
            and doc["event_key"] == match.split("_")[0]
            and doc.get("alliance") in ("red", "blue")
            and teams.get(doc["team"]) == doc["alliance"]
            and (doc.get("source") or {}).get("kind") != "manta_sim_truth"
            and all(
                v.get(k) == info[k] for k in ("width", "height", "fps", "frame_count")
            ),
            "clock diagnostic identity",
        )
        check(
            doc["keyframes"]
            and all(
                k["frame"] < info["frame_count"]
                and k.get("src") != "sim"
                and (
                    k["state"] != "visible"
                    or (
                        len(k.get("field_xy") or []) == 2
                        and all(math.isfinite(x) for x in k["field_xy"])
                    )
                )
                for k in doc["keyframes"]
            ),
            "invalid annotations",
        )
        al = gt.gt_track(doc, rt).alignment
        check(
            al["mode"] == "match_t0"
            and al["offset"] == 0
            and al["scale"] == 1
            and not al["warning"],
            "shifted reference",
        )
    try:
        h.validate_source(meta, fps, fp, docs)
    except ValueError as err:
        if str(err) != "missing or mismatched video fingerprint":
            raise
        return {
            "mode": "exploratory_clock_only",
            "strict_rejection": str(err),
            "label_fingerprint": docs[0]["video"]["fingerprint"],
            "capture_fingerprint": fp,
        }
    raise ValueError("use strict matching for identical recordings")


def _score_samples(match, meta, docs, roster, fp, fps, base, candidate, paths):
    from scripts import hindsight as h
    from web.field import gt_scoring as gt

    arms = {
        "delivered": meta,
        "measured": arm(base, meta),
        "speed": arm(base, meta, speed=True),
    }
    if candidate is not None:
        arms.update(
            optimizer=paths,
            shadow=arm(candidate, meta),
            shadow_speed=arm(candidate, meta, speed=True),
        )
    scores = {}
    paired = {}
    clock = MatchClock(base.periods)
    human = {}
    for doc in docs:
        check(
            doc["match_key"] == match
            and roster.get(str(doc["team"])) == doc["alliance"]
            and (doc.get("source") or {}).get("kind") != "manta_sim_truth",
            "unexpected truth",
        )
        tr = gt.gt_track(doc, gt.replay_from_meta(meta, src_fps=fps, fingerprint=fp))
        samples = defaultdict(list)
        for rf, state, xy in zip(tr.rf, tr.states, tr.xy):
            at = clock.at(rf)
            if at and state == "visible" and all(math.isfinite(v) for v in xy):
                samples[
                    "auto"
                    if at[0] == "auto"
                    else "teleop"
                    if at[1] < 130
                    else "endgame"
                ].append(xy)
        human[tr.team] = {
            k: {
                "visible": len(points),
                "span_xy_m": [round(float(max(v) - min(v)), 3) for v in zip(*points)],
            }
            for k, points in samples.items()
        }
    for name, source in arms.items():
        rt = gt.replay_from_meta(source, src_fps=fps, fingerprint=fp)
        result = gt.score_match(
            docs,
            rt,
            match_key=match,
            roster=roster,
            details=True,
            eval_step_s=0.25,
            match_radius_m=1.0,
            interp_max_gap_s=1.0,
        )
        per_team = {}
        outcomes = {}
        for robot in result["robots"]:
            t = robot["team"]
            rows = [
                s
                for s in robot["samples"]
                if s["processed"] and s["state"] == "visible"
            ]
            for s in rows:
                outcomes[t, s["rf"]] = (
                    "miss"
                    if s["slot"] is None
                    else "unnamed"
                    if not s["team"]
                    else "right"
                    if s["team"] == t
                    else "wrong"
                )
            named = [s for s in rows if s["slot"] is not None and s["team"]]
            per_team[t] = {
                "alignment": robot["alignment"],
                "processed": len(rows),
                "first_named": (named[0]["rf"], named[0]["team"]) if named else None,
                "last_named": (named[-1]["rf"], named[-1]["team"]) if named else None,
                "right": robot["visible"]["n_correct"],
                "wrong": robot["visible"]["n_wrong"],
            }
        check(
            outcomes
            and len(outcomes) == result["headline"]["n_processed"]
            and (not paired or outcomes.keys() == paired["delivered"].keys()),
            "unpaired visible samples",
        )
        paired[name] = outcomes
        counts = Counter(outcomes.values())
        scores[name] = {
            "teams": per_team,
            "samples": len(outcomes),
            "coverage": 1 - counts["miss"] / len(outcomes),
            **{key: counts[key] for key in ("right", "wrong", "unnamed", "miss")},
        }
    for name, prior in [
        ("shadow", "measured"),
        ("shadow_speed", "speed"),
        ("optimizer", "delivered"),
    ]:
        if name in paired:
            scores[name]["vs_" + prior] = dict(
                Counter(f"{paired[prior][k]}_to_{v}" for k, v in paired[name].items())
            )
            scores[name]["new_wrong"] = [
                {"team": t, "frame": f}
                for (t, f), v in paired[name].items()
                if v == "wrong" and paired[prior][t, f] != "wrong"
            ]
    return {"truth_hash": h.digest(docs), "arms": scores, "human_visible_phases": human}


def compare(match, meta, manifest, roster, obj, anchors, *, docs=None, diagnostic=None):
    check(docs is None or diagnostic is None, "choose one evaluation mode")
    teams, votes = validate(match, meta, manifest, roster, obj, anchors)
    lineup = {"alliances": {s: list(map(int, roster[s])) for s in ("red", "blue")}}

    def build(frames):
        md, error = loader.build_match(
            match.split("_")[0],
            match,
            {"id": manifest["id"]},
            {"summary": obj["summary"], "frames": frames},
            False,
            lineup,
            2026,
        )
        check(not error, error)
        return md

    base = build(meta["frames"])
    extra, stats = supported(base, obj, votes, teams, manifest["skip"], manifest["fps"])
    rows = [
        {
            "frame_num": f["frame_num"],
            "robots": list(extra.get(f["frame_num"], {}).values()),
        }
        for f in obj["frames"]
    ]
    additions = build(rows)
    check(
        sum(len(tm.samples) for tm in additions.teams.values()) == stats["bracketed"],
        "shadow additions lost on import",
    )
    new = {}
    for t, side in teams.items():
        team = int(t)
        old = base.teams.get(team, TeamMatch(team, side, None))
        added = additions.teams.get(team, TeamMatch(team, side, None))
        # Never write a confirmation flag. Distinct slot namespaces split speed windows at handoffs.
        fill = {
            s.frame_num: replace(s, evidence="measured", slot="shadow/" + s.slot)
            for s in added.samples
        }
        samples = [s for s in old.samples if s.frame_num not in fill] + list(
            fill.values()
        )
        new[team] = replace(old, samples=samples)
    candidate = replace(base, teams=new)
    before, after = summarize(base), summarize(candidate)
    for t in teams:
        before[t]["added_frames"] = 0
        after[t]["added_frames"] = (
            len(additions.teams[int(t)].samples) if int(t) in additions.teams else 0
        )
    schema = Counter()
    for f in meta["frames"]:
        for r in f["robots"]:
            if r.get("team_number"):
                schema["named"] += 1
                schema["missing_state"] += int("state" not in r)
                schema["missing_confirmation"] += int(
                    type(r.get("confirmed")) is not bool
                )
    exploratory = {}
    if diagnostic is not None:
        refs, info = diagnostic
        receipt = _clock_only(match, meta, refs, teams, info, manifest)
        exploratory["clock_diagnostic"] = receipt | _score_samples(
            match,
            meta,
            refs,
            teams,
            manifest["fingerprint"],
            manifest["fps"],
            base,
            candidate,
            obj,
        )
    return {
        **exploratory,
        "match": match,
        "before": before,
        "after": after,
        "replay_schema": dict(schema),
        "selection": dict(stats),
        "strict_truth": score_arms(
            match,
            meta,
            docs,
            teams,
            manifest["fingerprint"],
            manifest["fps"],
            base,
            candidate,
            obj,
        )
        if docs is not None
        else None,
    }


def hand_check(match):
    """Separate sanity check on current replays only. No transfer of labels into optimization."""
    import numpy as np

    from launcher.dev import replay_issues
    from scripts import score_ground_truth as scorer
    from web.field import ground_truth, gt_scoring

    match, _, replay = match.partition("@")
    row = scorer.replay_row(replay) if replay else scorer.latest_replays(match)[0]
    check(
        row["match_key"] == match
        and row["status"] == "complete"
        and match.startswith("2026"),
        "wrong replay",
    )
    rt = scorer.load_replay(row)
    path = scorer.REPLAYS_DIR / row["id"] / "meta.json"
    meta = read(path)
    summary = meta["summary"]
    check(
        not list(replay_issues(summary))
        and not summary.get("tracker_error")
        and not summary.get("reader_error"),
        "failed replay",
    )
    roster = scorer.match_roster(match)
    check(len(roster) == 6, "missing lineup")
    lineup = {
        "alliances": {
            s: [int(t) for t, a in roster.items() if a == s] for s in ("red", "blue")
        }
    }
    md, error = loader.build_match(
        match.split("_")[0], match, row, meta, False, lineup, 2026
    )
    check(not error, error)
    counts = defaultdict(Counter)
    docs = []
    alignments = Counter()
    clock = MatchClock(md.periods)
    for fn in sorted((ground_truth.GT_DIR / match).glob("*.json")):
        doc = read(fn)
        ground_truth.validate_gt(doc)
        docs.append(doc)
        check(
            doc["match_key"] == match and roster[str(doc["team"])] == doc["alliance"],
            "truth mismatch",
        )
        tr = gt_scoring.gt_track(doc, rt)
        alignments[tr.alignment["mode"]] += 1
        tm = md.teams.get(int(tr.team), TeamMatch(int(tr.team), tr.alliance, None))
        samples = {s.frame_num: s for s in tm.samples}
        track = motion.Evidence(tm.samples, tr.alliance, 2026).track
        supported_times = set(track.t[np.isfinite(track.speed)])
        seen = set()
        for f, st, pos in zip(tr.rf, tr.states, tr.xy):
            if st != "visible" or not np.isfinite(pos).all():
                continue
            n = rt.frame_nums[np.argmin(abs(rt.frame_nums - f))]
            if abs(n - f) > rt.spacing / 2 or n in seen or clock.at(n) is None:
                continue
            seen.add(n)
            s = samples.get(n)
            kind = s.evidence if s else "unknown"
            counts[kind]["frames"] += 1
            if s and kind != "unknown":
                close = math.dist((s.x, s.y), pos) <= 1.0
                counts[kind]["within_1m"] += int(close)
                if kind == "measured" and s.t_match in supported_times:
                    counts["speed_subset"]["frames"] += 1
                    counts["speed_subset"]["within_1m"] += int(close)
    check(alignments, "no hand labels")
    from scripts import hindsight as h

    return {
        "match": match,
        "replay": row["id"],
        "meta_sha256": h.file_hash(path),
        "fingerprint": rt.fingerprint,
        "alignment": dict(alignments),
        "visible": dict(counts),
        "diagnostic_only": score_arms(
            match, meta, docs, roster, rt.fingerprint, rt.src_fps, md
        ),
        "scouting": summarize(md),
    }


def totals(results):
    total = Counter()
    for item in results:
        for t, before in item["before"].items():
            after = item["after"][t]
            for label, row in [("before", before), ("after", after)]:
                total[label + "_s"] += row["evidence"]["observed_s"]
                total[label + "_counted"] += int(row["counted"])
                total[label + "_rated"] += sum(
                    p["performance"] is not None for p in row["phases"].values()
                )
                total[label + "_inactive"] += sum(
                    p["performance"] == 1 for p in row["phases"].values()
                )
            for k, p in after["phases"].items():
                old = before["phases"][k]
                total["new_inactivity"] += int(
                    p["performance"] == 1 and old["performance"] != 1
                )
                total["lost_time_phases"] += int(p["observed_s"] < old["observed_s"])
    total["delta_s"] = total["after_s"] - total["before_s"]
    return {k: round(v, 2) for k, v in total.items()}


def main():
    from scripts import hindsight as h
    from scripts import whole_match_optimizer as opt

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=h.private)
    parser.add_argument("--validation", type=h.private, default=h.HOME / "validation")
    parser.add_argument("--hand-check", action="append", default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--clock-diagnostic",
        type=Path,
        help="Exploratory only. Different human fingerprint, identical dimensions, frame count, fps and autonomous start.",
    )
    mode.add_argument(
        "--matched-gt",
        type=Path,
        help="Require exact human-source matches for every holdout. Pass the ground-truth parent directory.",
    )
    args = parser.parse_args()
    check(not args.output.exists(), "use a fresh output file")
    check(
        Movement.version == 2 and ratings.RATINGS_VERSION == 3,
        "unsupported scouting version",
    )
    pin = h.HOME / "experimental-baseline.json"
    cfg = read(pin)
    check(
        cfg["name"] == "subsequences-v1"
        and all(h.file_hash(Path(f)) == sha for f, sha in cfg["artifacts"].items()),
        "changed pin",
    )
    matches = []
    holdout = read(args.validation / "holdout.json")
    opt.validate(holdout, cfg)
    for pilot, entries in [(True, read(Path(cfg["plan"]))), (False, holdout)]:
        for entry in entries:
            item = artifacts(
                h.HOME,
                args.validation,
                cfg,
                entry,
                pilot,
                args.matched_gt,
                args.clock_diagnostic,
            )
            matches.append(item)
            print(item["match"], totals([item]))
    check(len({x["match"] for x in matches}) == len(matches), "duplicate match")
    report = {
        "version": 2,
        "pin": h.file_hash(pin),
        "script": h.file_hash(Path(__file__)),
        "sources": {
            name: h.file_hash(Path("web/scouting") / name)
            for name in (
                "motion.py",
                "ratings.py",
                "metrics/movement.py",
                "loader.py",
                "ranking.py",
                "model.py",
                "clock.py",
            )
        },
        "movement": Movement.version,
        "ratings": ratings.RATINGS_VERSION,
        "matches": matches,
        "totals": totals(matches),
        "hand_checks": [hand_check(m) for m in args.hand_check],
    }
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(report["totals"])


if __name__ == "__main__":
    main()
