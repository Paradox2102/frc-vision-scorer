"""Short quarter-speed crops from the two finished wireframe videos."""

import os
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from .curie import ROOT, TEAM
from .turn_samples import OUT


def reel():
    names = [ROOT / f"Curie-QM8-4-Wireframe-v{k}.mp4" for k in (2, 3)]
    videos = [cv2.VideoCapture(str(name)) for name in names]
    if not all(v.isOpened() and v.get(5) == 30 for v in videos):
        raise ValueError("Need both 30 fps renders")
    pose = np.load(OUT / "bumper-poses.npz")
    center = gaussian_filter1d(pose["rings"][:, :, 0, 1].mean(2) / 8, 2, axis=0)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
    info = ImageFont.truetype("DejaVuSans.ttf", 20)
    output = ROOT / "Curie-QM8-Turns-Slow.mp4"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1088x548",
        "-r",
        "15/2",
        "-i",
        "-",
        "-an",
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for team, first, last in [
            (2724, 390, 444),
            (6773, 902, 944),
            (3128, 2442, 2472),
        ]:
            j = TEAM.index(team)
            for v in videos:
                v.set(1, first)
            for i in range(first, last):
                canvas = Image.new("RGB", (1088, 548), "#0e141d")
                pen = ImageDraw.Draw(canvas)
                for x, label in [
                    (18, "Previous   /   v2"),
                    (564, "Motion-assisted   /   v3"),
                ]:
                    pen.text((x, 13), label, font=title, fill="#f2f5f9")
                pen.text(
                    (18, 505),
                    f"Curie QM8     /     Team {team}",
                    font=info,
                    fill="#f2f5f9",
                )
                pen.text(
                    (545, 505),
                    f"{i // 1800}:{i % 1800 / 30:05.2f}",
                    anchor="ma",
                    font=info,
                    fill="#ffdf58",
                )
                pen.text((1070, 505), "¼ speed", font=info, anchor="ra", fill="#f2f5f9")
                frame = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
                x, y = np.rint(center[i, j] - [135, 135]).astype(int)
                x = np.clip(x, 0, 1920 - 270)
                y = np.clip(y, 156, 703 - 220)
                for k, v in enumerate(videos):
                    ok, image = v.read()
                    if not ok:
                        raise ValueError(f"Missing frame {i}")
                    frame[52:492, 548 * k : 548 * k + 540] = cv2.resize(
                        image[y : y + 220, x : x + 270],
                        (540, 440),
                        interpolation=cv2.INTER_CUBIC,
                    )
                proc.stdin.write(frame.data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Clip encoding failed")
    for v in videos:
        v.release()


if __name__ == "__main__":
    os.umask(0o077)
    reel()
