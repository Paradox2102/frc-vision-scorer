"""Short design comparisons on two real Curie QM8 tracks, with no new model fit."""

import base64
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from .bumper_style import STYLES, draw, project, registration
from .curie import ROOT, TEAM, cameras

DEST = ROOT / "bumper"
CLIPS = ((6497, 1392), (6773, 6276))
N = 90
CW, CH = 312, 214


def segment(team, first):
    cal = cameras()[0]
    data = np.load(ROOT / "q8.npz")
    final = np.load(ROOT.parent / "combined.npz")
    j = TEAM.index(team)
    idx = (first + 2 * np.arange(N) - data["frames"][0]) / 6
    i = idx.astype(int)
    if not np.all(final["source"][np.unique(np.r_[i, i + 1]), j] == 1):
        raise ValueError("preview needs a continuous main view")
    xy = data["xy"][:, j]
    xy = xy[i] + (idx - i)[:, None] * (xy[i + 1] - xy[i])
    yaw = final["yaw"][:, j]
    angle = np.unwrap(yaw[i] + (idx - i) * np.angle(np.exp(1j * (yaw[i + 1] - yaw[i]))))
    # Keep the crop moving smoothly while allowing the robot to move within it.
    centers = cal.project_checked(np.c_[xy, np.full(N, 0.41)], margin_px=None)[0]
    crops = np.rint(gaussian_filter1d(centers, 5, axis=0) - [CW / 2, CH / 2]).astype(
        int
    )
    cap = cv2.VideoCapture(str(ROOT / "game.mp4"))
    cap.set(1, first)
    tiles = []
    corrections = []
    for k, origin in enumerate(crops):
        ok, image = cap.read()
        if not ok:
            raise ValueError(first + k * 2)
        cap.grab()
        x, y = origin
        tile = image[y : y + CH : 2, x : x + CW]
        tile = cv2.resize(tile, (CW, CH), interpolation=cv2.INTER_LINEAR)
        rings = (
            project(cal, xy[k], angle[k] + np.deg2rad(np.arange(-30, 31, 3))) - origin
        )
        corrections.append(registration(tile, rings, team == 6497))
        tiles.append(tile)
    cap.release()
    offsets = gaussian_filter1d(np.array(corrections, float), 1.8, axis=0)
    angles = gaussian_filter1d(angle + np.deg2rad(3 * offsets[:, 2]), 2)
    poses = project(cal, xy[:, None], angles)
    poses += offsets[:, None, None, :2] - crops[:, None, None]
    return np.stack(tiles), poses


def layout():
    margin = 18
    label = 164
    gap = 6
    header = 58
    im = Image.new(
        "RGB",
        (label + CW * 2 + gap + margin, header + 5 * CH + 4 * gap + margin),
        (14, 20, 29),
    )
    d = ImageDraw.Draw(im)

    def text(x, y, s, size, weight="Semibold", color="#f1f5fa"):
        face = ImageFont.truetype(
            f"/usr/share/fonts/truetype/open-sans/OpenSans-{weight}.ttf", size
        )
        d.text((x, y), s, font=face, fill=color, anchor="lm")

    text(margin, header // 2, "CURIE  /  QM8", 15, "Bold", "#c4cdd9")
    for j, (team, _) in enumerate(CLIPS):
        x = label + j * (CW + gap)
        color = "#ff8383" if j == 0 else "#80c1ff"
        d.rounded_rectangle((x, header // 2 - 8, x + 5, header // 2 + 9), 2, fill=color)
        text(x + 14, header // 2, str(team), 22, "Bold")
    text(
        label + CW * 2 + gap - 144,
        header // 2,
        "Yellow = intake",
        17,
        "Semibold",
        "#ffe435",
    )
    slots = []
    for i, name in enumerate(STYLES):
        y = header + i * (CH + gap)
        text(margin, y + CH // 2 - 24, str(i + 1), 42, "Bold", "#ffffff")
        text(margin, y + CH // 2 + 20, name, 20, "Semibold", "#c4cdd9")
        if i:
            d.line((margin, y - 3, label - 24, y - 3), fill="#344050")
        slots.append(
            [(slice(y, y + CH), slice(x, x + CW)) for x in (label, label + CW + gap)]
        )
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), slots


def main():
    os.umask(0o077)
    DEST.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    clips = [segment(*clip) for clip in CLIPS]
    board, slots = layout()
    h, w = board.shape[:2]
    filename = DEST / "Curie-QM8-bumper-styles"
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        "20",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(filename.with_suffix(".mp4")),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for i in range(N):
            for style, row in enumerate(slots):
                for j, (frames, rings) in enumerate(clips):
                    board[row[j]] = draw(frames[i], rings[i], style, j == 0)
            if i == 16:
                cv2.imwrite(str(filename.with_suffix(".png")), board)
            encoder.stdin.write(board.data)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")
    boxes = [[[x.start, y.start, CW, CH] for y, x in row] for row in slots]
    template = Path(__file__).with_suffix(".html").read_text()
    template = template.replace("/*STYLES*/[]", json.dumps(STYLES)).replace(
        "/*SLOTS*/[]", json.dumps(boxes)
    )
    media = base64.b64encode(filename.with_suffix(".mp4").read_bytes()).decode()
    filename.with_suffix(".html").write_text(template.replace("__VIDEO__", media))


if __name__ == "__main__":
    main()
