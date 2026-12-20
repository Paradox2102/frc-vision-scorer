"""Render a private 1080p review video from the detached whole-match solver.

Use the source video, run metadata, solver output directory and calibration
archive from the same run. Markers are projected positions, including robots
hidden by field structures. No evaluation labels are read.
"""

import argparse
import json
import os
import subprocess
from bisect import bisect_left
from collections import deque
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts import hindsight as h
from scripts.hindsight_panel_archive import camera_version, endgame_frame, load_camera
from scripts.hindsight_panels import layout
from web.field.field_model import FieldModel
from web.field.radar import Radar
from web.field.season import layout_for_event

INK = (26, 20, 15)
WHITE = (248, 248, 246)
MUTED = (188, 170, 149)
ACCENT = (191, 230, 97)
COLORS = {"blue": (255, 176, 58), "red": (93, 80, 255)}
AA = cv2.LINE_AA


def at(frames, times, t, step):
    """Only interpolate between adjacent updates on one connected path."""
    j = bisect_left(times, t)
    if j < len(times) and times[j] == t:
        return frames[j]["robots"]
    if j == 0 or j == len(times) or times[j] - times[j - 1] > step:
        return []
    w = (t - times[j - 1]) / (times[j] - times[j - 1])
    right = {r["slot"]: r for r in frames[j]["robots"]}
    out = []
    for a in frames[j - 1]["robots"]:
        b = right.get(a["slot"])
        if b:
            xy = [(1 - w) * x + w * y for x, y in zip(a["field_pos"], b["field_pos"])]
            state = (
                "estimated" if "estimated" in (a["state"], b["state"]) else "visible"
            )
            out.append(dict(a, field_pos=xy, state=state))
    return out


@lru_cache(maxsize=512)
def glyph(text, size):
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    l, t, r, b = font.getbbox(text)
    img = Image.new("L", (r - l, b - t))
    ImageDraw.Draw(img).text((-l, -t), text, font=font, fill=255)
    return np.asarray(img)[:, :, None].astype(np.float32) / 255


def caption(img, text, x, y, size, color=WHITE, center=False):
    mask = glyph(text, size)
    height, width = mask.shape[:2]
    x -= width // 2 if center else 0
    y -= height // 2
    patch = img[y : y + height, x : x + width]
    patch[:] = patch * (1 - mask) + np.asarray(color, np.float32) * mask


def dot(img, p, col, state, radius):
    if state == "visible":
        cv2.circle(img, p, radius + 2, INK, -1, AA)
        cv2.circle(img, p, radius, col, -1, AA)
        cv2.circle(img, p, radius // 3, WHITE, -1, AA)
    elif state == "estimated":
        for a in range(0, 360, 90):
            for color, thick in ((INK, 5), (col, 3)):
                cv2.ellipse(img, p, (radius, radius), 0, a, a + 60, color, thick, AA)
    else:
        x, y = p
        cv2.line(img, (x - radius, y), (x + radius, y), MUTED, 3, AA)


def draw_labels(img, points, size, lift):
    """Keep numbers clear of other labels and the centres of nearby robots."""
    used = []
    labels = []
    height, width = img.shape[:2]
    for (x, y), r in points:
        team = r["team_number"]
        color = COLORS[r["alliance"]]
        state = r["state"]
        w = glyph(team, size).shape[1] // 2 + 9
        b = size // 2 + 6
        options = []
        for dy in (-lift, -lift - 2 * b - 5, lift):
            for dx in (0, -2 * w, 2 * w, -4 * w, 4 * w):
                u = min(width - w - 3, max(w + 3, x + dx))
                v = min(height - b - 3, max(b + 3, y + dy))
                clashes = sum(
                    abs(u - i) < w + j + 4 and abs(v - k) < 2 * b + 4
                    for i, k, j in used
                )
                covers = sum(
                    abs(u - i) < w + 9 and abs(v - k) < b + 9 for (i, k), _ in points
                )
                options.append(
                    (
                        1000 * clashes
                        + 300 * covers
                        + abs(dx)
                        + abs(dy)
                        + (dy > 0) * lift,
                        u,
                        v,
                    )
                )
        _, u, v = min(options)
        used.append((u, v, w))
        cv2.line(img, (x, y), (u, v), INK, 4, AA)
        cv2.line(img, (x, y), (u, v), color, 2, AA)
        labels.append((team, u, v, w, b, color, state))
    # Draw leaders first so they never strike through another team number.
    for team, u, v, w, b, color, state in labels:
        cv2.rectangle(img, (u - w, v - b), (u + w, v + b), INK, -1)
        cv2.rectangle(img, (u - w, v - b), (u + w, v + b), color, 2, AA)
        caption(img, team, u, v, size, WHITE if state == "visible" else color, True)
    for p, r in points:
        dot(img, p, COLORS[r["alliance"]], r["state"], max(6, size // 3))


def display_version(corner, t, cutoff=None):
    """Use the job's active calibration for drawing, even after a camera refit."""
    if corner.get("status") == "adopted" and not corner.get("segments"):
        corner = dict(corner, status="kept")
    return camera_version(corner, t, cutoff=cutoff)


class Overlay:
    def __init__(self, info, summary, uploads, title, fps):
        self.fps = fps
        self.roster = info["roster"]
        self.summary = summary
        self.event = info["match"].split("_")[0]
        self.views = layout(uploads, info["match"])
        self.cutoff = endgame_frame(self.event, summary)
        self.uploads = uploads
        self.cameras = {}
        self.trails = {}
        self.bar = self.views["main"][3]
        if self.views["main"][:3] != [0, 0, 1920] or not 600 <= self.bar <= 725:
            raise ValueError("Expected a 1080p three-panel broadcast")
        self.base = np.full((1080, 1920, 3), INK, np.uint8)
        y = self.bar + 24
        caption(self.base, "PARALLAX", 20, y, 21, ACCENT)
        if glyph(title, 22).shape[1] > 525:
            raise ValueError("Shorten the match title")
        caption(self.base, title, 174, y, 22)
        for i, (state, label) in enumerate(
            [("visible", "Measured"), ("estimated", "Estimated"), (None, "Missing")]
        ):
            x = 742 + 166 * i
            dot(self.base, (x, y), WHITE, state, 8)
            caption(self.base, label, x + 20, y, 18)
        model = FieldModel.load(layout_for_event(self.event))
        self.map = Radar(model.length_m, model.width_m, 32, field_model=model)
        self.field = cv2.convertScaleAbs(self.map.render([], pieces=[]), alpha=0.62)
        main = self.camera("main", summary["calibration_version"])
        a, b = [main.field_to_image((x, model.width_m / 2, 0.1))[0] for x in (6, 10)]
        self.flip = a > b
        if self.flip:
            # Rotate the field for red-left broadcasts, keeping the legend upright.
            self.field = cv2.flip(self.field, -1)
            for x, side in ((0, "red"), (self.map.w - 55, "blue")):
                self.field[-24:, x : x + 55] = INK
                caption(
                    self.field,
                    side.upper(),
                    x + 27,
                    self.map.h - 12,
                    13,
                    COLORS[side],
                    True,
                )
        self.panels = {}
        for i, name in enumerate(("corner_left", "corner_right")):
            x, y, w, hgt = self.views[name]
            scale = min(652 / w, (1080 - self.bar - 96) / hgt)
            pw, ph = round(w * scale), round(hgt * scale)
            cx = 336 + 1248 * i
            self.panels[name] = (
                cx - pw // 2,
                self.bar + 48 + (1080 - self.bar - 96 - ph) // 2,
                pw,
                ph,
            )
        self.sides = ("red", "blue") if self.flip else ("blue", "red")

    def camera(self, name, version):
        key = name, version
        if key not in self.cameras:
            self.cameras[key] = load_camera(
                self.event, name, version, self.views[name], uploads=self.uploads
            )
        return self.cameras[key]

    def view(self, img, rows, name, t):
        main = name == "main"
        version = (
            self.summary["calibration_version"]
            if main
            else display_version(
                self.summary["corner_calibration"][name], t, cutoff=self.cutoff
            )
        )
        if not version:
            cv2.rectangle(img, (0, 0), (195, 30), INK, -1)
            caption(img, "REFERENCE ONLY", 10, 15, 16, MUTED)
            return
        if not rows:
            return
        cam = self.camera(name, version)
        uv, valid = cam.project_checked([(*r["field_pos"], 0.10) for r in rows], 0)
        scale = np.array(img.shape[1::-1]) / self.views[name][2:]
        points = [
            (tuple(np.rint(p * scale).astype(int)), r)
            for p, r, ok in zip(uv, rows, valid)
            if ok
        ]
        draw_labels(img, points, 24 if main else 16, 91 if main else 49)

    def render(self, src, rows, t):
        img = self.base.copy()
        img[: self.bar] = src[: self.bar]
        self.view(img[: self.bar], rows, "main", t)
        for name, (u, v, pw, ph) in self.panels.items():
            x, y, w, hgt = self.views[name]
            patch = img[v : v + ph, u : u + pw]
            cv2.resize(src[y : y + hgt, x : x + w], (pw, ph), dst=patch)
            self.view(patch, rows, name, t)
        field = self.field.copy()
        points = []
        self.trails = {r["slot"]: self.trails.get(r["slot"], deque()) for r in rows}
        for r in rows:
            u, v = self.map.field_to_pixel(r["field_pos"])
            if self.flip:
                u, v = self.map.w - 1 - u, self.map.h - 1 - v
            p = round(u), round(v)
            points.append((p, r))
            trail = self.trails[r["slot"]]
            trail.append((t, p))
            while trail[0][0] < t - 1.5 * self.fps:
                trail.popleft()
            cv2.polylines(
                field,
                [np.int32([p for _, p in trail])],
                False,
                COLORS[r["alliance"]],
                2,
                AA,
            )
        draw_labels(field, points, 15, 24)
        x, y = 960 - self.map.w // 2, (1080 + self.bar + 48 - self.map.h) // 2
        img[y : y + self.map.h, x : x + self.map.w] = field
        states = {r["team_number"]: r["state"] for r in rows}
        for i, side in enumerate(self.sides):
            teams = sorted((k for k, v in self.roster.items() if v == side), key=int)
            for j, k in enumerate(teams):
                x = 104 + 1248 * i + 186 * j
                dot(img, (x, 1056), COLORS[side], states.get(k), 8)
                caption(img, k, x + 21, 1056, 21, WHITE if k in states else MUTED)
        seconds = int(t / self.fps)
        label = f"SOURCE  {seconds // 60:02d}:{seconds % 60:02d}     FRAME  {t:05d}"
        caption(img, label, 1560, self.bar + 24, 18, MUTED)
        return img


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("solved", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--uploads", type=Path, default=Path("web/uploads"))
    parser.add_argument("--nvenc", action="store_true")
    a = parser.parse_args()
    info = json.loads((a.solved / "inputs.json").read_bytes())
    paths = json.loads((a.solved / "paths.json").read_bytes())
    meta = a.run / "meta.json"
    if info["hashes"]["meta"] != h.file_hash(meta) or info[
        "fingerprint"
    ] != h.gt.video_fingerprint(a.video):
        raise ValueError("Video or replay differs from solver inputs")
    frames = paths["frames"]
    times = [r["frame_num"] for r in frames]
    summary = json.loads(meta.read_bytes())["summary"]
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 29 <= fps <= 61 or (cap.get(3), cap.get(4)) != (1920, 1080):
        raise ValueError("Expected 1080p source at 30 to 60 fps")
    stride = round(fps / 30)
    step = round(fps / summary["fps"])
    overlay = Overlay(info, summary, a.uploads, a.title or info["match"], fps)
    start, end = times[0], times[-1]
    codec = (
        ["h264_nvenc", "-preset", "p5", "-cq", "19", "-b:v", "0"]
        if a.nvenc
        else ["libx264", "-preset", "veryfast", "-crf", "18"]
    )
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-s",
        "1920x1080",
        "-pix_fmt",
        "bgr24",
        "-r",
        str(fps / stride),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        *codec,
        "-g",
        "60",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(a.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for t in range(end + 1):
            if not cap.grab():
                raise OSError(f"Early video end before frame {t}")
            if t < start or (t - start) % stride:
                continue
            ok, src = cap.retrieve()
            if not ok:
                raise OSError(f"Bad source frame {t}")
            rows = at(frames, times, t, step)
            enc.stdin.write(overlay.render(src, rows, t))
    cap.release()
    if enc.returncode:
        raise subprocess.CalledProcessError(enc.returncode, cmd)
    print(a.output.name, start, end, (end - start) // stride + 1, fps / stride)


if __name__ == "__main__":
    main()
