"""Render brackets and wireframes from a muted QM8 broadcast and shared poses."""

import argparse
import os
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .bumper_style import STYLES, draw
else:
    from bumper_style import STYLES, draw

OUTPUT = (1, 3)
RECTS = ((0, 156, 1920, 703), (0, 750, 949, 1080), (970, 750, 1920, 1080))


def paint(frame, rings, visible, directed, red, style):
    image = frame.copy()
    # Draw distant robots first. Keep the original dividers and lower third clear.
    for j, c in sorted(
        zip(*np.nonzero(visible)), key=lambda index: rings[index][1, :, 1].mean()
    ):
        points = rings[j, c]
        x, y, w, h = cv2.boundingRect(points.reshape(-1, 2))
        left, top, right, bottom = RECTS[c]
        x0, x1 = max(left, x - 30), min(right, x + w + 30)
        y0, y1 = max(top, y - 30), min(bottom, y + h + 30)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = image[y0:y1, x0:x1]
        roi[:] = draw(roi, points - [x0, y0], style, red[j], directed=directed[j])
    image[982:1059, 510:1410] = frame[982:1059, 510:1410]
    return image


def video_source(exe, video, start, n):
    # The recording is flagged progressive but moving robots show combing.
    # Select the same 60 Hz samples as the tracker before interpolating fields.
    return [
        exe,
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(start / 60),
        "-threads",
        "4",
        "-i",
        str(video),
        "-an",
        "-filter_threads",
        "4",
        "-vf",
        r"select=not(mod(n\,2)),bwdif=mode=send_frame:parity=tff",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        str(n),
        "-pix_fmt",
        "bgr24",
        "-f",
        "rawvideo",
        "-",
    ]


def encode(exe, output):
    return [
        exe,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x1080",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-filter_threads",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-threads",
        "7",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]


def render(folder, previews, *, refined=False, turns=False, match=None):
    styles = (3,) if refined or turns or match else OUTPUT
    suffix = "-v3" if turns else "-v2" if refined else ""
    data = np.load(folder / "bumper-poses.npz")
    rings = data["rings"].astype(np.float32) / 8
    visible, known = data["visible"], data["directed"]
    red = data["red"] if "red" in data else np.isin(data["teams"], [2637, 2724, 6497])
    if match and ("red" not in data or str(data["match"]) != match):
        raise ValueError("Expected matching poses and alliance colors")
    start = int(data["start"])
    n = len(rings)
    video = folder / "game.mp4"
    exe = shutil.which("ffmpeg")
    if not exe:
        from imageio_ffmpeg import get_ffmpeg_exe

        exe = get_ffmpeg_exe()
    if previews:
        for f in previews:
            i = (f - start) // 2
            raw = subprocess.check_output(video_source(exe, video, start + 2 * i, 1))
            frame = np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3)
            for style in styles:
                out = paint(frame, rings[i], visible[i], known[i], red, style)
                cv2.imwrite(str(folder / f"bumper/{f}-{style + 1}.jpg"), out)
        return
    with ExitStack() as stack:
        reader = stack.enter_context(
            subprocess.Popen(video_source(exe, video, start, n), stdout=subprocess.PIPE)
        )
        writers = {
            style: stack.enter_context(
                subprocess.Popen(
                    encode(
                        exe,
                        folder
                        / f"Curie-{match or 'QM8'}-{style + 1}-{STYLES[style]}{suffix}.mp4",
                    ),
                    stdin=subprocess.PIPE,
                )
            )
            for style in styles
        }
        for i in range(n):
            raw = reader.stdout.read(1920 * 1080 * 3)
            if len(raw) != 1920 * 1080 * 3:
                raise ValueError(f"Missing frame {start + i * 2}")
            frame = np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3)
            for style, writer in writers.items():
                out = paint(frame, rings[i], visible[i], known[i], red, style)
                writer.stdin.write(out.data)
            if i % 500 == 0:
                print(i, n, flush=True)
        reader.stdout.close()
        for writer in writers.values():
            writer.stdin.close()
        if reader.wait() or any(w.wait() for w in writers.values()):
            raise RuntimeError("video pipeline failed")
    print("complete", n, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--preview", nargs="+", type=int)
    version = parser.add_mutually_exclusive_group()
    version.add_argument(
        "--refined",
        action="store_true",
        help="Render only #4 with a separate v2 filename.",
    )
    version.add_argument(
        "--turns", action="store_true", help="Render the 30 Hz yaw track as #4 v3."
    )
    version.add_argument(
        "--match",
        choices=["SF13", "Final1"],
        help="Render a held-out Curie playoff with #4.",
    )
    args = parser.parse_args()
    render(
        args.directory,
        args.preview,
        refined=args.refined,
        turns=args.turns,
        match=args.match,
    )
