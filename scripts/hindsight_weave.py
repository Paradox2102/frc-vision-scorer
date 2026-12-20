"""Make a private 30 Hz interlaced evaluation fixture from a 60 Hz MantaSim export."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from scripts import hindsight as h


def markings(truth, *, stress=False):
    """Check the rendered masks, without making any assumptions about camera visibility."""
    teams = [str(t) for side in ("red", "blue") for t in truth["match"][side]]
    if len(set(teams)) != 6 or any(
        len(truth["match"][k]) != 3 for k in ("red", "blue")
    ):
        raise ValueError("expected six distinct teams")
    masks = {}
    for robot in (truth.get("domainRand") or {}).get("robots", []):
        team = str(robot["team"])
        faces = robot.get("numberFaces")
        if team in masks or str(robot.get("shownNumber", team)) != team:
            raise ValueError("duplicate robot or substituted number")
        if (
            not isinstance(faces, list)
            or len(faces) != 4
            or any(type(v) is not bool for v in faces)
        ):
            raise ValueError("expected four face flags per robot")
        masks[team] = faces
    if not masks and stress:
        return {"group": "legacy", "masks": {}}
    if set(teams) != set(masks):
        raise ValueError("missing bumper audit")
    if any(sum(faces) < 3 for faces in masks.values()) and not stress:
        raise ValueError("fewer than three numbered faces")
    return {"group": "stress" if stress else "primary", "masks": masks}


def align(truth):
    """Top field sets the time reference. Preserve original timestamps and poses."""
    markings(truth)
    src, video = truth["frames"], truth["video"]
    if (
        not truth.get("simulated")
        or video["fps"] != 60
        or len(src) != video["frameCount"]
        or not src
        or len(src) % 2
    ):
        raise ValueError("expected a complete 60 Hz recording")
    for i, frame in enumerate(src):
        if (
            frame["frame"] != i
            or not abs(frame["ptsUs"] - i * 1e6 / 60) <= 1
            or not abs(frame["truth"]["t"] - i / 60) < 0.03
        ):
            raise ValueError("simulator clock mismatch")
    frames = [dict(f, frame=i) for i, f in enumerate(src[::2])]
    return dict(
        truth,
        frames=frames,
        video=dict(
            video,
            fps=30,
            frameCount=len(frames),
            codec="h264",
            bitrate=8000000,
            lastMatchTime=frames[-1]["truth"]["t"],
        ),
    )


def verify(video, truth):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_frames,field_order:frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(video),
            ]
        )
    )
    s, v = info["streams"][0], truth["video"]
    if (
        s["field_order"] != "tt"
        or s["avg_frame_rate"] != "30/1"
        or (s["width"], s["height"]) != (v["width"], v["height"])
        or int(s["nb_frames"]) != len(truth["frames"])
    ):
        raise ValueError("weave format mismatch")
    for f, ref in zip(info["frames"], truth["frames"], strict=True):
        if abs(float(f["best_effort_timestamp_time"]) * 1e6 - ref["ptsUs"]) > 2:
            raise ValueError("encoded clock mismatch")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=h.private, required=True)
    args = parser.parse_args()
    truth = align(json.loads(args.truth.read_bytes()))
    args.out.mkdir(parents=True)
    video = args.out / "video.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-n",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(args.video),
            "-vf",
            "tinterlace=mode=interleave_top",
            "-c:v",
            "libx264",
            "-flags",
            "+ilme+ildct",
            "-x264-params",
            "tff=1",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-maxrate",
            "8M",
            "-bufsize",
            "16M",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "4",
            "-an",
            str(video),
        ],
        check=True,
    )
    verify(video, truth)
    h.save(args.out / "truth-1080p30.json", truth)
    print("Verified top fields", len(truth["frames"]), h.file_hash(video))


if __name__ == "__main__":
    main()
