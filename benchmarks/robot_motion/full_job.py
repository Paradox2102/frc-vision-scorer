"""Submit one whole-match trial to the local scorer and retain a private audit copy."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from launcher import dev

from .full_runs import ARMS, FIRING, MATCHES, audit_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("match", choices=(*MATCHES, *FIRING))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.arm == "repeat" and args.match in FIRING:
        parser.error("Repeats are only scored on the four position-labelled matches.")
    os.umask(0o077)
    dest = args.archive / f"{args.match}-{args.arm}"
    if dest.exists():
        parser.error(f"Audit copy already exists at {dest}")
    settings = {
        "tracking_backend": "detector",
        "detector_batch_size": 1,
        "whole_match": True,
        "whole_match_motion": True,
        "whole_match_reuse": True,
        "whole_match_models": ARMS[args.arm],
        "window_labels_lineup_min_p": 0.9,
        "window_labels_reader": "student_only",
        "gallery_enabled": False,
        "event_lineup": False,
        "announcer": False,
        "robot_height_sidecar": False,
        "hud_post_render": False,
    }
    args.archive.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.archive) as tmp:
        name = f"{dest.name}-{Path(tmp).name}"
        dev.run(
            argparse.Namespace(
                name=name,
                match=args.match,
                port=args.port,
                dry_run=False,
                config_json=json.dumps(settings),
            )
        )
        rec = dev.saved(name)
        replay = dev.ROOT / "web/replays" / rec["job_id"]
        folder = Path(tmp)
        (folder / "record.json").write_text(json.dumps(rec))
        shutil.copyfile(dev.RUNS / name / "job.json", folder / "job.json")
        for f in ("meta.json", "whole_match.json", "floor_fuel.json.gz"):
            if f == "floor_fuel.json.gz" and args.match.startswith("2025"):
                continue
            shutil.copyfile(replay / f, folder / f)
        audit_run(folder, args.match, args.arm)
        (folder / "ok").touch()
        folder.rename(dest)


if __name__ == "__main__":
    main()
