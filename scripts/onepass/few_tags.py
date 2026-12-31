"""Command line for tag matching (web/field/onepass/tag_match.py): calibrate the cameras of whole events."""

import cv2
import numpy as np

from web.field.onepass.tag_match import (  # noqa: F401 - scripts and tests use these names from here
    CELL, FOUND, PAD, SIDE, SQUARE, carry, expected, fit, grow, is_tag, landmark_start, locate, packed, project, readable, seek, solve, spot, template)


def panels(layout):
    """Corner crops made symmetric. Graphics over one panel can make the layout finder cut it short, and a banner across
    the seam can make it take both ends for a single wide panel."""
    out = {n: tuple(int(v) for v in c["crop"]) for n, c in layout.items()}
    ends = [n for n in out if n.startswith("corner")]
    if len(ends) == 1 and out[ends[0]][2] > 1800:
        _, y, _, h = out[ends[0]]
        out["corner_left"], out["corner_right"] = (0, y, 955, h), (965, y, 955, h)
    a, b = out.get("corner_left"), out.get("corner_right")
    if a and b and abs(a[1] - b[1]) <= 6 and a[0] <= 6 and 1914 <= b[0] + b[2] <= 1920:
        w = min(max(a[2], b[2]), 960)
        out["corner_left"], out["corner_right"] = (0, a[1], w, a[3]), (1920 - w, b[1], w, b[3])
    return out


def mains(cal, videos, docs, only):
    """Main cameras: solve every match, then give the event's best solution to the others."""
    import json

    from web.field import auto_calibrate as ac
    from web.field import season
    from web.field.calibration import CameraCalibration
    from web.field.field_model import FieldModel

    events = {}
    for f, d in docs:
        events.setdefault(d["match"].split("_")[0], []).append((f, d))
    for event, rows in events.items():
        if only and not any(d["match"] in only for _, d in rows):
            continue
        game = season.season_for_event(event)
        fm, stop = FieldModel.load(game.tag_layout), ac.endgame_cutoff(game, (18.0, 1e9))["cutoff_s"] if game.endgame_layout_switch else 140.0
        solved = []
        for f, d in rows:
            crop = tuple(int(v) for v in d["layout"]["main"]["crop"])
            picture = ac.median_frame(videos / event / f"{d['match']}.mp4", crop, 18.0, stop, n=31)
            result, report = solve(picture, fm)
            worst = max(report["left_out_m"].values()) if report.get("left_out_m") else 9.0
            solved.append((report["status"] == "ready", len(report["read"]) + len(report.get("found", {})), -worst, d["match"], result, report, picture, crop, f, d))
        best = max(solved, key=lambda r: r[:4])
        if not best[0]:
            continue
        for ready, tags, _, key, result, report, picture, crop, f, d in solved:
            how = "tag_match"
            if key != best[3] and tags < best[1]:
                moved, check = carry(best[4], best[6], picture, fm)
                if check["status"] == "ready":
                    result, report, how = moved, {**check, "from": best[3]}, "carried"
            if report["status"] != "ready":
                continue
            result.crop_region = crop
            d["cameras"]["main"] = {"status": "ready", "method": how, "metrics": report, "calibration": json.loads(json.dumps(result.to_json()))}
            f.write_text(json.dumps(d, indent=1))
            cv2.imwrite(str(cal / f"{key}_main.jpg"), ac.render_overlay(picture, result, fm, {}, []))
            print(key, "main", how, {k: report[k] for k in ("tags_off_px", "points", "turned_deg", "from", "left_out_m", "camera_at") if k in report}, flush=True)


def main():
    """python -m scripts.onepass.few_tags CAL VIDEOS [MATCH ...]: second pass over calibrate_event results for cameras it
    could not solve. CAL/kits.json collects lenses and mounting positions from cameras with at least four tags."""
    import json
    import sys
    from pathlib import Path

    from web.field import auto_calibrate as ac
    from web.field import season
    from web.field.field_model import FieldModel

    cal, videos, only = Path(sys.argv[1]), Path(sys.argv[2]), set(sys.argv[3:])
    memory = cal / "kits.json"
    kits = json.loads(memory.read_text()) if memory.exists() else {}
    docs = [(f, json.loads(f.read_text())) for f in sorted(cal.glob("*_*.json"))]
    todo = [(f, d, n) for f, d in docs if not only or d["match"] in only for n in panels(d["layout"]) if n.startswith("corner")]
    pictures = {}
    mains(cal, videos, docs, only)
    for final in (False, True):  # first the cameras that can prove their own lens, then the ones that need a hint
        for f, d, n in todo:
            key, year = d["match"], d["match"][:4]
            if d["cameras"].get(n, {}).get("method") == "few_tags" and d["cameras"][n]["status"] == "ready":
                continue
            game = season.season_for_event(key.split("_")[0])
            fm, crop = FieldModel.load(game.tag_layout), panels(d["layout"])[n]
            if (key, n) not in pictures:
                stop = ac.endgame_cutoff(game, (18.0, 1e9))["cutoff_s"] if game.endgame_layout_switch else 140.0
                pictures[key, n] = ac.median_frame(videos / key.split("_")[0] / f"{key}.mp4", crop, 18.0, stop, n=31)
            hints = []
            if final:
                for focal, k1, at in (v for k, v in kits.items() if k.startswith(year)):
                    # The two ends are half a turn apart around the middle of the field. Try both: a panel's place on the
                    # screen does not say which end it shows, and some events swap them.
                    hints += [(focal, k1, np.array(at)), (focal, k1, np.array([game.field_m[0] - at[0], game.field_m[1] - at[1], at[2]]))]
            result, report = solve(pictures[key, n], fm, hints)
            tags = len(report["read"]) + len(report.get("found", {}))
            if not final and (report["status"] != "ready" or tags < 4 or len(report["read"]) < 3):
                continue
            if report["status"] == "ready" and tags >= 4 and f"{year}/{n}" not in kits:
                kits[f"{year}/{n}"] = [report["focal"], report["k1"], report["camera_at"]]
                memory.write_text(json.dumps(kits, indent=1))
            doc = {"status": report["status"], "method": "few_tags", "metrics": report}
            if result is not None:
                result.crop_region = crop
                doc["calibration"] = json.loads(json.dumps(result.to_json()))
                cv2.imwrite(str(cal / f"{key}_{n}.jpg"), ac.render_overlay(pictures[key, n], result, fm, {}, []))
            if report["status"] == "ready" or d["cameras"].get(n, {}).get("status") != "ready":
                d["cameras"][n] = doc
                f.write_text(json.dumps(d, indent=1))
            print(key, n, report["status"], "read", report["read"], "found", report.get("found"), "left out", report.get("left_out_m"), report.get("camera_at"), flush=True)


if __name__ == "__main__":
    main()
