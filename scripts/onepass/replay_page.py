"""Files for the layered replay page: a clean video, and the geometry that the page draws on top of it.

    python -m scripts.onepass.replay_page OUT_DIR REPLAY_ID=slug:"Title" [...]
    python -m scripts.onepass.replay_page OUT_DIR --page 2026 [LINK_TO_THE_OTHER_YEAR]      index.html, one page per season

OUT_DIR gets field.json (CAD edges), matches.json, and per match slug.json with positions, headings, shots and lenses, plus
slug-1.mp4, slug-2.mp4, ... each under the size limit of a hosted file. A mirrored feed is written the right way round.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from scripts.onepass.watch import Scene
from web.field.onepass import layers

LIMIT_S, RATE = 200, "1150k"  # seconds and bit rate of one part: at most 30 MB, and ten matches fit the 256 MB of one hosted page


def listed(out, row):
    """Add or replace a match in matches.json."""
    known = json.loads((out / "matches.json").read_text()) if (out / "matches.json").exists() else []
    (out / "matches.json").write_text(json.dumps([m for m in known if m["slug"] != row["slug"]] + [row], indent=1))


def geometry(scene):
    cams = {name: lens({"crop_region": c.crop_region, "K": c.K, "D": c.D, "rvec": c.rvec, "tvec": c.tvec}) for name, c in scene.cams.items()}
    teams = [{"team": t, "side": scene.roster[t], "x": ints(scene.track[t][:, 0], 1000), "y": ints(scene.track[t][:, 1], 1000),
              "h": ints(np.degrees(scene.face[t]), 10), "sure": ints(scene.sure[t], 100), "seen": scene.seen[t].astype(int).tolist(),
              "hub": ints(scene.rate[t, "hub"], 10), "other": ints(scene.rate[t, "other"], 10)} for t in scene.teams]
    index = {t: i for i, t in enumerate(scene.teams)}
    scores, last = [], None
    for t, s in zip(scene.times, scene.scores, strict=False):
        now = (int(s.get("blue", 0)), int(s.get("red", 0)))
        if now != last:
            scores.append([round(float(t), 2), *now])
            last = now
    return {"season": 2026, "times": np.round(scene.times, 3).tolist(), "cams": cams, "teams": teams,
            "balls": [[round(float(t), 3), index[k], int(kind == "hub")] for t, k, kind in scene.balls],
            "gains": [[round(t, 2), {index[k]: round(v, 3) for k, v in g.items() if k in index}] for t, g in scene.gains],
            "scores": scores, "seconds": scene.seconds, "mirrored": scene.mirrored, "loose": scene.loose}


def film(scene, out, slug):
    """Parts of the broadcast from the first to the last solved moment, at up to 30 pictures a second."""
    from web.field.camera_orientation import open_capture

    stride, first = max(1, round(scene.fps / 30)), round(scene.times[0] * scene.fps)
    count = (round(scene.times[-1] * scene.fps) - first) // stride + 1
    rate, parts = scene.fps / stride, []
    pieces = int(np.ceil(count / rate / LIMIT_S))
    cap = open_capture(scene.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    for k in range(pieces):
        a, b = round(count * k / pieces), round(count * (k + 1) / pieces)
        start = (first + a * stride) / scene.fps
        name = f"{slug}-{k + 1}.mp4"
        cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo", "-s", "1920x1080", "-pix_fmt", "bgr24", "-r", f"{rate:.6f}", "-i", "pipe:0",
               "-ss", f"{start:.4f}", "-t", f"{(b - a) / rate:.4f}", "-i", str(scene.source), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "slow", "-b:v", RATE,
               "-maxrate", "4000k", "-bufsize", "8M", "-g", "90", "-bf", "5", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "48k", "-ac", "1", "-movflags", "+faststart", str(out / name)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for _ in range(b - a):
                ok, image = cap.read()
                if not ok:
                    break
                enc.stdin.write(image.tobytes())
                for _ in range(stride - 1):
                    cap.grab()
        parts.append({"file": name, "start": round(start, 4), "length": round((b - a) / rate, 4), "bytes": (out / name).stat().st_size})
        print(name, f"{(out / name).stat().st_size / 1e6:.1f} MB", flush=True)
    return parts, rate


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if sys.argv[2] == "--page":
        season = int(sys.argv[3])
        (out / "index.html").write_text(layers.page(season, f"{season} match replays", (sys.argv[4], f"{4051 - season} matches") if sys.argv[4:] else None))
        return
    for spec in [a for a in sys.argv[2:] if a != "--keep-video"]:
        rid, _, rest = spec.partition("=")
        slug, _, title = rest.partition(":")
        scene = Scene(rid)
        if "--keep-video" in sys.argv:  # only the overlay data changed
            old = json.loads((out / f"{slug}.json").read_text())
            parts, rate = old["parts"], old["fps"]
        else:
            parts, rate = film(scene, out, slug)
        doc = {"slug": slug, "title": title, "key": scene.key, "fps": round(rate, 4), "parts": parts, **layers.geometry(scene),
               **(layers.said(json.loads(heard.read_text()), scene.teams) if (heard := Path("web/replays") / rid / "calls.json").is_file() else {}),
               **(layers.called(json.loads(ruled.read_text()), scene.teams) if (ruled := Path("web/replays") / rid / "fouls.json").is_file() else {})}
        (out / f"{slug}.json").write_text(json.dumps(doc, separators=(",", ":")))
        listed(out, {"slug": slug, "title": title, "key": scene.key, "season": 2026, "seconds": scene.seconds})
        field = layers.plan(scene.key.split("_")[0], out)
        (out / "field.json").write_text(json.dumps(field, separators=(",", ":")))
        print(slug, f"{(out / f'{slug}.json').stat().st_size / 1e3:.0f} KB", {k: len(v) for k, v in field["edges"].items()})


if __name__ == "__main__":
    main()
