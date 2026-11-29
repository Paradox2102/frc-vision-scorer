#!/usr/bin/env python3
"""Standalone floor-fuel runner for any existing completed replay.

Decodes the replay's source video at ~10 fps bursts around 2 Hz emit ticks,
reuses the replay's stored camera calibrations and draw.jsonl.gz robot boxes,
optionally runs yolo26n.pt person detection to mask foreground staff/refs,
writes ``floor_fuel.json.gz``, and optionally exports visual diagnostic PNGs.

Example:
    .venv/bin/python scripts/floor_fuel_run.py \
        --replay 36bb5d6d-215c-4b5f-ae70-21bfb824ea61 \
        --diag-dir data/eval/floor_fuel/real_qm8_v1
"""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from web import hud_labels
from web.field import store as field_store
from web.field.field_model import FieldModel
from web.field.floor_fuel import (
    FloorFuelConfig,
    FloorFuelTracker,
    ViewSpec,
    save_floor_fuel,
    score_yellow_fuel,
)
from web.field.fuel_launch import FuelLaunchConfig, FuelLaunchDetector, extract_volleys
from web.field.match_order import select_epoch
from web.field.occlusion import hub_prisms
from web.field.radar import Radar, RadarTrack
from web.scouting import field_rules
from web.scouting.clock import MatchClock


def _load_roster_alliance(replay_id: str, db_path: Path) -> dict[str, str]:
    if not db_path.is_file():
        return {}
    try:
        conn = sqlite3.connect(str(db_path))
        row = conn.execute(
            "SELECT blue_teams, red_teams FROM replays WHERE id = ?",
            (replay_id,),
        ).fetchone()
        conn.close()
        if row:
            return hud_labels.roster_alliance_map(row[0], row[1])
    except Exception:
        pass
    return {}


def _resolve_video(replay_id: str, db_path: Path, override: str | None) -> Path:
    if override:
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(f"Video not found: {p}")
        return p
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT source_video_path, match_key, event_key FROM replays WHERE id = ?",
        (replay_id,),
    ).fetchone()
    conn.close()
    if not row:
        raise RuntimeError(f"Replay {replay_id} not in {db_path}")
    src = row[0]
    if src and Path(src).is_file():
        return Path(src)
    # Fallback: check web/uploads/<basename>
    if src:
        cand = REPO / "web" / "uploads" / Path(src).name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Source video missing for replay {replay_id}: {src}")


def _load_replay_views(meta: dict, main_only: bool = False) -> list[ViewSpec]:
    summary = meta.get("summary") or {}
    hs = summary.get("hud_static") or {}
    ev = hs.get("event_key")
    match_key = summary.get("match_label") or ""
    main_vid = hs.get("calibration_version") or summary.get("calibration_version")

    def pick_cal(cam: str, vid: str | None):
        vers = field_store.load_versions(ev, cam)
        chosen = next((v for v in vers if v["version_id"] == vid), None) if vid else None
        if chosen is None:
            chosen = select_epoch(vers, match_key)
        return chosen["calibration"] if chosen else None

    main_cal = pick_cal(hs.get("camera") or "main", main_vid)
    if main_cal is None:
        raise RuntimeError(f"No main calibration found for event={ev} version={main_vid}")

    mw, mh = main_cal.image_size
    main_crop = tuple(main_cal.crop_region) if main_cal.crop_region else (0, 0, int(mw), int(mh))
    # Mask center scoreboard + corner score badges (leaving upper-left/right air clear for high arcs)
    main_masks = list(main_cal.masks or ()) + [
        (int(round(mw * 0.22)), 0, int(round(mw * 0.56)), int(round(mh * 0.18))),
        (0, 0, int(round(mw * 0.16)), int(round(mh * 0.11))),
        (int(round(mw * 0.84)), 0, int(round(mw * 0.16)), int(round(mh * 0.11))),
    ]
    views = [ViewSpec(name="main", cal=main_cal, crop=main_crop, masks=main_masks, is_corner=False)]

    if not main_only:
        cc_meta = summary.get("corner_calibration") or {}
        for vrec in hs.get("views") or ():
            vname = vrec["name"]
            if vname == "main":
                continue
            vid = (cc_meta.get(vname) or {}).get("version_id")
            ccal = pick_cal(vname, vid)
            if ccal is None:
                continue
            crop = tuple(int(c) for c in vrec["crop"])
            masks = [tuple(int(c) for c in m) for m in (vrec.get("masks") or ())]
            views.append(ViewSpec(name=vname, cal=ccal, crop=crop, masks=masks, is_corner=True))
    return views


def _load_draw_by_frame(draw_path: Path) -> dict[int, dict]:
    out = {}
    if not draw_path.is_file():
        return out
    with gzip.open(draw_path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = json.loads(raw)
            except ValueError:
                break
            fn = d.get("frame_num")
            if fn is not None:
                out[int(fn)] = d
    return out


def run_replay(args) -> dict:
    t0 = time.perf_counter()
    replay_dir = Path(args.replay_dir) if args.replay_dir else (REPO / "web" / "replays" / args.replay)
    meta = json.loads((replay_dir / "meta.json").read_text())
    summary = meta.get("summary") or {}
    video_path = _resolve_video(args.replay, Path(args.db), args.video)
    roster_alliance = _load_roster_alliance(args.replay, Path(args.db))
    views = _load_replay_views(meta, main_only=args.main_only)

    season_stem = (summary.get("hud_static") or {}).get("field_season") or "2026-rebuilt-welded"
    fm = FieldModel.load(season_stem)
    prisms = hub_prisms(fm)
    rules = field_rules.auto_rules(2026)
    az = rules.alliance_zone_x if rules else fm.length_m / 3.0

    cfg = FloorFuelConfig(
        cell_m=args.cell_m,
        sample_hz=args.sample_hz,
        burst_frames=args.burst_frames,
        burst_quantile=args.burst_quantile,
        grazing_exp=args.grazing_exp,
        ema_tau_s=args.ema_tau_s,
        yolo_piece_weights=(None if args.no_yolo_pieces else "models/fuel_yolo26s.pt"),
    )
    tracker = FloorFuelTracker((fm.length_m, fm.width_m), views, config=cfg,
                               prisms=prisms, alliance_zone_x=az)
    launch_det = (
        FuelLaunchDetector((fm.length_m, fm.width_m), views, cfg=FuelLaunchConfig(),
                           prisms=prisms, alliance_zone_x=az)
        if not args.no_launches else None
    )

    draw_by_fn = _load_draw_by_frame(replay_dir / "draw.jsonl.gz")
    meta_by_fn = {int(f["frame_num"]): f for f in (meta.get("frames") or ()) if "frame_num" in f}
    clock = MatchClock(summary.get("periods") or [])

    person_model = None
    if args.persons:
        from ultralytics import YOLO
        person_model = YOLO(str(REPO / "yolo26n.pt"))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0

    # Walk the meta frames (usually ~10 fps or ~5 fps)
    meta_fns = sorted(meta_by_fn)
    if not meta_fns:
        raise RuntimeError("No frames in meta.json")

    radar = Radar(fm.length_m, fm.width_m, px_per_m=56, field_model=fm) if args.diag_dir else None
    diag_dir = Path(args.diag_dir) if args.diag_dir else None
    diag_times = [float(x) for x in args.diag_times.split(",") if x.strip()] if diag_dir else []
    saved_diags = set()

    # Sub-select frames: emit every ~1/sample_hz s, plus preceding burst_frames meta frames.
    # When launch detection is enabled, visit all meta_fns (~5-10 Hz) so volleys have crisp timing.
    period_frames = max(1, int(round(vid_fps / cfg.sample_hz)))
    emit_fns = []
    last_ef = None
    for fn in meta_fns:
        if last_ef is None or (fn - last_ef) >= period_frames:
            emit_fns.append(fn)
            last_ef = fn
    emit_set = set(emit_fns)

    fn_to_idx = {fn: i for i, fn in enumerate(meta_fns)}
    floor_needed = set()
    for ef in emit_fns:
        idx = fn_to_idx[ef]
        for k in range(cfg.burst_frames):
            j = max(0, idx - k)
            floor_needed.add(meta_fns[j])
    needed_set = set(meta_fns) if launch_det is not None else floor_needed

    start_fn = max(0, min(needed_set) - 1)
    end_fn = max(needed_set)
    if start_fn > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_fn)

    snapshots = []
    launch_timeline = []
    cached_pboxes: dict[str, list] = {}
    last_p_t = -1e9
    prev_full_bgr = None
    prev_full_fi = -999
    fi = start_fn
    while fi <= end_fn:
        if fi not in needed_set:
            if (fi + 1) in needed_set:
                ok_p, full_p = cap.read()
                if not ok_p:
                    break
                prev_full_bgr = full_p
                prev_full_fi = fi
                fi += 1
                continue
            if not cap.grab():
                break
            fi += 1
            continue
        ok, full_bgr = cap.read()
        if not ok:
            break

        view_frames = {}
        prev_view_frames = {}
        has_adj_prev = (prev_full_bgr is not None and prev_full_fi == fi - 1)
        for v in views:
            cx, cy, cw, ch = v.crop
            view_frames[v.name] = full_bgr[cy:cy + ch, cx:cx + cw]
            if has_adj_prev:
                prev_view_frames[v.name] = prev_full_bgr[cy:cy + ch, cx:cx + cw]
        prev_full_bgr = full_bgr
        prev_full_fi = fi

        t_s = float(fi) / vid_fps
        mrec = meta_by_fn.get(fi) or {}
        drec = draw_by_fn.get(fi) or {}

        # Robot boxes from draw.jsonl.gz (non-ghost boxes) + field positions from meta.json
        slot_info = {}
        for r in (mrec.get("robots") or ()):
            if not (r.get("slot") and r.get("field_pos")):
                continue
            tn = hud_labels.norm_team(r.get("team_number"))
            al = (roster_alliance.get(tn) if tn else None) or str(r.get("alliance") or "blue")
            slot_info[r["slot"]] = (
                str(tn or r["slot"]),
                al,
                float(r["field_pos"][0]), float(r["field_pos"][1]),
            )
        rboxes = {v.name: [] for v in views}
        robots_by_view = {v.name: [] for v in views}
        for e in drec.get("main") or ():
            if e.get("box") and not e.get("ghost"):
                rboxes["main"].append(e["box"])
                info = slot_info.get(e.get("slot"))
                if info:
                    robots_by_view["main"].append({
                        "key": info[0], "alliance": info[1], "x": info[2], "y": info[3], "box": e["box"],
                    })
        for cname, entries in (drec.get("corners") or {}).items():
            if cname in rboxes:
                for e in entries or ():
                    if e.get("box"):
                        rboxes[cname].append(e["box"])
                        info = slot_info.get(e.get("slot"))
                        if info:
                            robots_by_view[cname].append({
                                "key": info[0], "alliance": info[1], "x": info[2], "y": info[3], "box": e["box"],
                            })

        if person_model is not None and view_frames and (t_s - last_p_t) >= 0.45:
            # Run person masking on ALL views (main + corners) every 0.5 s so yellow-shirted
            # foreground staff don't leak through main OR corner cameras.
            vnames = list(view_frames.keys())
            vimgs = [view_frames[n] for n in vnames]
            res_list = person_model(vimgs, classes=[0], conf=0.30, verbose=False)
            cached_pboxes = {
                n: (res.boxes.xyxy.cpu().numpy().tolist() if res is not None and res.boxes is not None else [])
                for n, res in zip(vnames, res_list or ())
            }
            last_p_t = t_s
        pboxes = cached_pboxes

        rpos = [r["field_pos"] for r in (mrec.get("robots") or ())
                if r.get("field_pos") and r.get("state") == "visible"]

        clk = clock.at(fi) if clock.ok else None
        period = clk[0] if clk else None
        t_match = clk[1] if clk else None
        remaining = clk[2] if clk else None

        active_launches = []
        if launch_det is not None:
            lstates = launch_det.update(
                t_s, view_frames, robots_by_view,
                person_boxes=pboxes, all_robot_boxes=rboxes,
                prev_view_frames=(prev_view_frames if has_adj_prev else None),
                prev_dt_s=(1.0 / vid_fps if has_adj_prev else None),
            )
            launch_timeline.append((float(t_match) if t_match is not None else t_s, lstates))
            active_launches = launch_det.active_radar_actions()

        if fi not in floor_needed:
            fi += 1
            continue

        is_emit = fi in emit_set
        snap = tracker.update(
            frame_num=fi, t_s=t_s, view_frames=view_frames,
            robot_boxes=rboxes, person_boxes=pboxes, robot_positions_m=rpos,
            t_match=t_match, period=period, remaining=remaining,
            force_emit=is_emit,
        )
        if is_emit and snap is not None:
            snap["launches"] = active_launches
            snapshots.append(snap)
            if diag_dir is not None and t_match is not None:
                for dt_target in diag_times:
                    if dt_target not in saved_diags and t_match >= dt_target:
                        saved_diags.add(dt_target)
                        rtracks = [
                            RadarTrack(
                                pos=tuple(r["field_pos"]),
                                alliance=(
                                    roster_alliance.get(hud_labels.norm_team(r.get("team_number")) or "")
                                    or r.get("alliance")
                                ),
                                team=str(r["team_number"]) if r.get("team_number") else None,
                                state=r.get("state", "visible"),
                            )
                            for r in (mrec.get("robots") or ()) if r.get("field_pos")
                        ]
                        rad_img = radar.render(
                            rtracks,
                            floor_fuel={"density": tracker.density, "clusters": snap["clusters"]},
                            pieces=snap.get("pieces"),
                            launches=active_launches,
                        )
                        vis_main = view_frames["main"].copy()
                        py = score_yellow_fuel(vis_main, cfg)
                        tint = np.zeros_like(vis_main); tint[:, :, 1] = 255
                        vis_main = np.where((py > 0.35)[:, :, None],
                                            (vis_main * 0.65 + tint * 0.35).astype(np.uint8), vis_main)
                        if launch_det is not None:
                            for u0, v0, du, dv in launch_det._last_tracklets.get("main", ()):
                                cv2.arrowedLine(vis_main, (int(u0), int(v0)),
                                                (int(u0 + du * 2.5), int(v0 + dv * 2.5)),
                                                (0, 255, 255), 2, tipLength=0.35)
                        for b in rboxes.get("main", ()):
                            cv2.rectangle(vis_main, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 200, 0), 2)
                        for b in pboxes.get("main", ()):
                            cv2.rectangle(vis_main, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 255), 2)
                        w_out = max(rad_img.shape[1], 1100)
                        top_h = int(round(vis_main.shape[0] * w_out / vis_main.shape[1]))
                        bot_h = int(round(rad_img.shape[0] * w_out / rad_img.shape[1]))
                        out = np.vstack([
                            cv2.resize(vis_main, (w_out, top_h), interpolation=cv2.INTER_AREA),
                            cv2.resize(rad_img, (w_out, bot_h), interpolation=cv2.INTER_AREA),
                        ])
                        act_txt = " ".join(f"{ln['robot']}:{ln['action'][0].upper()}" for ln in active_launches)
                        cv2.putText(out, f"t_match={t_match:.1f}s  zones: B={snap['zones']['blue_alliance']['mass']:.2f} "
                                         f"N={snap['zones']['neutral']['mass']:.2f} R={snap['zones']['red_alliance']['mass']:.2f} m2  "
                                         f"pieces={len(snap.get('pieces') or ())}  {act_txt}",
                                    (12, top_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
                        diag_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(diag_dir / f"real_t{int(round(dt_target)):03d}s.png"), out)
        fi += 1

    cap.release()
    elapsed = time.perf_counter() - t0
    out_path = Path(args.out) if args.out else (replay_dir / "floor_fuel.json.gz")
    doc = tracker.build_document(
        snapshots, season=season_stem,
        meta={"replay_id": args.replay, "video_path": str(video_path)},
    )
    volleys = extract_volleys(launch_timeline) if launch_det is not None else []
    doc["volleys"] = volleys
    save_floor_fuel(out_path, doc)
    return {
        "replay_id": args.replay,
        "out_path": str(out_path),
        "n_snapshots": len(snapshots),
        "n_volleys": len(volleys),
        "elapsed_s": round(elapsed, 2),
        "file_kb": round(out_path.stat().st_size / 1024.0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Run FloorFuelTracker standalone on a replay")
    ap.add_argument("--replay", required=True, help="Replay UUID")
    ap.add_argument("--replay-dir", default=None)
    ap.add_argument("--db", default=str(REPO / "frc_scorer.db"))
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None, help="Output .json.gz path (default: inside replay dir)")
    ap.add_argument("--diag-dir", default=None, help="Save visual diagnostic PNGs here")
    ap.add_argument("--diag-times", default="2,18,50,95,135")
    ap.add_argument("--sample-hz", type=float, default=2.0)
    ap.add_argument("--cell-m", type=float, default=0.25)
    ap.add_argument("--burst-frames", type=int, default=3)
    ap.add_argument("--burst-quantile", type=float, default=0.0)
    ap.add_argument("--grazing-exp", type=float, default=0.75)
    ap.add_argument("--ema-tau-s", type=float, default=0.60)
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--persons", action="store_true", help="Run yolo26n.pt person masking")
    ap.add_argument("--no-launches", action="store_true", help="Disable shooting/passing detector")
    ap.add_argument("--no-yolo-pieces", action="store_true", help="Use BEV peaks instead of models/fuel_yolo26s.pt")
    args = ap.parse_args()

    res = run_replay(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
