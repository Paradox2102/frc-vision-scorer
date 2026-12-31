"""Files for the layered replay page: a clean video, and the geometry that the page draws on top of it.

    python -m scripts.onepass.replay_page OUT_DIR REPLAY_ID=slug:"Title" [...]

OUT_DIR gets field.json (CAD edges), matches.json, and per match slug.json with positions, headings, shots and lenses, plus
slug-1.mp4, slug-2.mp4, ... each under the size limit of a hosted file. A mirrored feed is written the right way round.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from scripts.onepass.watch import SHORTEST, Scene

LIMIT_S, RATE = 84, "2700k"  # seconds and bit rate of one part: about 29 MB


def ints(a, scale):
    return [None if not np.isfinite(v) else int(round(float(v) * scale)) for v in a]


def geometry(scene):
    cams = {}
    for name, c in scene.cams.items():
        d = np.zeros(5)
        raw = np.ravel(c.D)[:5]
        d[:len(raw)] = raw
        cams[name] = {"crop": list(c.crop_region), "K": np.round(c.K, 4).tolist(), "D": np.round(d, 6).tolist(),
                      "R": np.round(cv2.Rodrigues(c.rvec)[0], 7).tolist(), "t": np.round(np.ravel(c.tvec), 5).tolist()}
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
    return {"times": np.round(scene.times, 3).tolist(), "cams": cams, "teams": teams,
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
               "-ss", f"{start:.4f}", "-t", f"{(b - a) / rate:.4f}", "-i", str(scene.source), "-map", "0:v", "-map", "1:a?", "-c:v", "h264_nvenc", "-preset", "p7",
               "-tune", "hq", "-multipass", "fullres", "-rc", "vbr", "-b:v", RATE, "-maxrate", "5200k", "-bufsize", "9M", "-g", "60", "-bf", "2", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "64k", "-ac", "1", "-movflags", "+faststart", str(out / name)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for _ in range(b - a):
                ok, image = cap.read()
                if not ok:
                    break
                enc.stdin.write(image.tobytes())
                for _ in range(stride - 1):
                    cap.grab()
        parts.append({"file": name, "start": round(start, 4), "length": round((b - a) / rate, 4)})
        print(name, f"{(out / name).stat().st_size / 1e6:.1f} MB", flush=True)
    return parts, rate


def flat_map(layout, out, margin=0.75, wide=1500):
    """AdvantageScope's flat field drawing as field.jpg, cut a little outside the walls. Returns the metres it covers.

    The balls laid out for the start are painted over: they are gone within seconds and hide robots."""
    from web.field import field2d

    name = field2d._stem_for_layout(layout)
    if name is None:
        return None
    meta, image = json.loads((field2d.FIELD2D_DIR / f"{name}.json").read_text()), cv2.imread(str(field2d.FIELD2D_DIR / f"{name}.jpg"))
    (x0, y0), (x1, y1) = meta["field_top_left_px"], meta["field_bottom_right_px"]
    sx, sy = (x1 - x0) / meta["field_length_m"], (y1 - y0) / meta["field_width_m"]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    balls = cv2.inRange(hsv, (15, 90, 60), (35, 255, 255))
    balls = cv2.dilate(cv2.morphologyEx(balls, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), np.ones((5, 5), np.uint8))
    count, _, boxes, _ = cv2.connectedComponentsWithStats(balls)
    for x, y, w, h, area in boxes[1:count]:
        if area < 600 or x < x0 or x + w > x1 or y < y0 or y + h > y1:
            continue
        x, y, w, h = x - 12, y - 12, w + 24, h + 24  # with their shadow
        share = np.linspace(0, 1, w)[None, :, None]  # from the open carpet on both sides
        image[y:y + h, x:x + w] = (1 - share) * image[y:y + h, x - 9:x - 3].mean(1, keepdims=True) + share * image[y:y + h, x + w + 3:x + w + 9].mean(1, keepdims=True)
        for c in range(x, x + w):  # a line on the carpet that ran under the balls
            if image[y - 3, c].min() > 170:
                image[y:y + h, c] = image[y - 3, c]
    a, b, c, d = (int(round(v)) for v in (x0 - margin * sx, y0 - margin * sy, x1 + margin * sx, y1 + margin * sy))
    b, d = max(0, b), min(image.shape[0], d)
    part = image[b:d, a:c]
    cv2.imwrite(str(out / "field.jpg"), cv2.resize(part, (wide, round(wide * part.shape[0] / part.shape[1])), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return [round(v, 4) for v in ((a - x0) / sx, (y1 - d) / sy, (c - x0) / sx, (y1 - b) / sy)]


def main():
    from web.field.field_model import FieldModel
    from web.field.season import layout_for_event, wireframe_for

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    known = json.loads((out / "matches.json").read_text()) if (out / "matches.json").exists() else []
    for spec in [a for a in sys.argv[2:] if a != "--keep-video"]:
        rid, _, rest = spec.partition("=")
        slug, _, title = rest.partition(":")
        scene = Scene(rid)
        if "--keep-video" in sys.argv:  # only the overlay data changed
            old = json.loads((out / f"{slug}.json").read_text())
            parts, rate = old["parts"], old["fps"]
        else:
            parts, rate = film(scene, out, slug)
        doc = {"slug": slug, "title": title, "key": scene.key, "fps": round(rate, 4), "parts": parts, **geometry(scene)}
        (out / f"{slug}.json").write_text(json.dumps(doc, separators=(",", ":")))
        known = [m for m in known if m["slug"] != slug] + [{"slug": slug, "title": title, "key": scene.key, "seconds": scene.seconds}]
        fm = FieldModel.load(layout_for_event(scene.key.split("_")[0]))
        keep = {**SHORTEST, "hub": 0.62, "outpost": 0.6}  # lines cross on a small screen: fewer inner edges than in the film
        edges = {name: [np.round(np.ravel(e), 3).tolist() for e in rows if np.linalg.norm(np.subtract(e[3:], e[:3])) >= keep.get(name, 0.2)]
                 for name, rows in (wireframe_for(fm) or {}).items()}
        (out / "field.json").write_text(json.dumps({"length": fm.length_m, "width": fm.width_m, "map": flat_map(fm.season, out), "edges": edges}, separators=(",", ":")))
        print(slug, f"{(out / f'{slug}.json').stat().st_size / 1e3:.0f} KB", {k: len(v) for k, v in edges.items()})
    (out / "matches.json").write_text(json.dumps(known, indent=1))


if __name__ == "__main__":
    main()
