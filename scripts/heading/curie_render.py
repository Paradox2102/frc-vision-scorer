"""Render the muted three-camera broadcast and field heading dials from overlay.npz."""

import argparse
import math
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

AA = cv2.LINE_AA
FONT = cv2.FONT_HERSHEY_DUPLEX
INK = (29, 20, 13)
WHITE = (248, 248, 248)
MUTED = (192, 174, 152)
YELLOW = (92, 238, 255)
HELD = (216, 208, 198)
BLUE = (255, 177, 72)
RED = (114, 110, 255)


def label(im, text, pos, scale, color=WHITE, width=1, font=FONT):
    cv2.putText(im, text, pos, font, scale, color, width, AA)


def arrow(im, x, y, dx, dy, col, size=1):
    length = max(1, math.hypot(dx, dy))
    u, v = dx / length, dy / length
    tip = np.array([x + dx, y + dy])
    axis = np.array([u, v]) * size
    norm = np.array([-v, u]) * size
    p = np.int32(
        np.rint(
            [
                tip,
                tip - axis * 24 + norm * 14,
                tip - axis * 19,
                tip - axis * 24 - norm * 14,
            ]
        )
    )
    start = (round(x), round(y))
    end = tuple(np.int32(np.rint(tip - axis * 12)))
    cv2.line(im, start, end, INK, round(15 * size), AA)
    cv2.polylines(im, [p], True, INK, round(7 * size), AA)
    cv2.line(im, start, end, col, round(7 * size), AA)
    cv2.fillConvexPoly(im, p, col, AA)
    cv2.circle(im, start, round(9 * size), INK, -1, AA)
    cv2.circle(im, start, round(5 * size), col, -1, AA)


def stamp(im, team, x, y, color, show):
    cv2.rectangle(im, (x - 36, y - 16), (x + 36, y + 16), INK, -1)
    cv2.rectangle(im, (x - 36, y - 16), (x - 31, y + 16), color, -1)
    label(im, str(team), (x - 25, y + 7), 0.65, WHITE if show else MUTED, 1)


def overlay(im, teams, angle, source, markers, index):
    # All estimates use the same field heading, reprojected separately for each view.
    labels = []
    for c in range(3):
        for j, t in enumerate(teams):
            x, y, dx, dy, ok = map(int, markers[j, c])
            if not ok:
                continue
            x1, x2 = (0, 1920) if c == 0 else ((0, 960) if c == 1 else (960, 1920))
            y1, y2 = (150, 702) if c == 0 else (752, 1080)
            if not (x1 <= x < x2 and y1 <= y < y2):
                continue
            if source[j]:
                arrow(
                    im[y1:y2, x1:x2],
                    x - x1,
                    y - y1,
                    dx,
                    dy,
                    HELD if source[j] == 4 else YELLOW,
                    1 if c == 0 else 0.78,
                )
            if c == 0:
                # Keep the team tag clear of the arrow and of neighbouring tags.
                for xo, yo in [
                    (0, -74),
                    (0, -110),
                    (-70, -64),
                    (70, -64),
                    (0, 74),
                    (0, -146),
                ]:
                    a, b = max(40, min(1880, x + xo)), max(173, y + yo)
                    if abs(x + dx - a) < 45 and abs(y + dy - b) < 30 and source[j]:
                        continue
                    if all(abs(a - p) > 74 or abs(b - q) > 34 for _, p, q in labels):
                        break
                labels.append((j, a, b))
    for j, x, y in labels:
        stamp(im, teams[j], x, y, BLUE if j < 2 else RED, source[j])
    strip = im[1080:]
    strip[:] = INK
    label(strip, "CURIE  /  QM 8", (30, 42), 0.92, WHITE, 2)
    sec = index // 30
    label(
        strip,
        f"{sec // 60:02d}:{sec % 60:02d}    FIELD HEADINGS",
        (31, 79),
        0.54,
        MUTED,
    )
    for j, team in enumerate(teams):
        x = 346 + j * 273
        color = BLUE if j < 2 else RED
        cv2.line(strip, (x - 75, 23), (x - 75, 88), (78, 61, 48), 1)
        cv2.circle(strip, (x, 55), 39, color, 2, AA)
        for d, e in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
            cv2.line(
                strip,
                (x + d * 34, 55 + e * 34),
                (x + d * 37, 55 + e * 37),
                color,
                2,
                AA,
            )
        code = source[j]
        if code:
            a = angle[j]
            arrow(
                strip,
                x,
                55,
                31 * math.cos(a),
                -31 * math.sin(a),
                HELD if code == 4 else YELLOW,
                0.72,
            )
        else:
            cv2.line(strip, (x - 9, 55), (x + 9, 55), MUTED, 2, AA)
        label(strip, str(team), (x + 58, 49), 0.92, color, 2)
        label(
            strip,
            ("UNKNOWN", "MAIN", "LEFT CAM", "RIGHT CAM", "HELD")[code],
            (x + 59, 81),
            0.59,
            WHITE if code else MUTED,
        )
    label(strip, "INTAKE SIDE", (1658, 44), 0.78, YELLOW, 2)
    label(strip, "0 deg = field right", (1659, 79), 0.6, MUTED)


def render(folder, previews):
    data = np.load(folder / "overlay.npz")
    markers, angle, source, teams = (
        data[k] for k in ("markers", "angle", "source", "teams")
    )
    cap = cv2.VideoCapture(str(folder / "game.mp4"))
    assert cap.isOpened() and abs(cap.get(5) - 60) < 0.1
    out = np.empty((1192, 1920, 3), np.uint8)
    start = int(data["start"])
    n = len(angle)
    if previews:
        for f in previews:
            i = (f - start) // 2
            cap.set(1, start + 2 * i)
            ret, out[:1080] = cap.read()
            if not ret:
                raise RuntimeError(f)
            overlay(out, teams, angle[i], source[i], markers[i], i)
            cv2.imwrite(str(folder / f"preview{f}.jpg"), out)
        return
    exe = shutil.which("ffmpeg")
    if not exe:
        from imageio_ffmpeg import get_ffmpeg_exe

        exe = get_ffmpeg_exe()
    cap.set(1, start)
    command = [
        exe,
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x1192",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-threads",
        "8",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(folder / "Curie-QM8-Heading.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
        for i in range(n):
            ret, out[:1080] = cap.read()
            if not ret:
                raise RuntimeError(start + 2 * i)
            cap.grab()
            overlay(out, teams, angle[i], source[i], markers[i], i)
            writer.stdin.write(out.data)
            if i % 600 == 0:
                print(i, n, flush=True)
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("encoder failed")
    cap.release()


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--preview", nargs="+", type=int)
    args = parser.parse_args()
    render(args.directory, args.preview)
