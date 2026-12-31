"""Run one real scorer job in this process, against this checkout's own database and replay folder.

    python -m scripts.onepass.job 2026casnd_qm14 VIDEO.mp4 [--config '{"announcer":false}'] [--score]

Use a separate worktree with a copy of the database: the newest complete replay of a match is the one scouting uses.
"""

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path


async def run(a):
    sys.path[:0] = [str(Path("web").resolve())]
    from web import app, database, judge_lifecycle
    from web.job_config import JobConfig

    judge_lifecycle.configure_app_reader()  # the app does this when it starts
    event = a.match.split("_")[0]
    names = json.loads(a.names.read_text()) if a.names else {}  # in the app the loaded event brings them
    app.current_event = {"event_key": event, "event_name": event, "matches": [], "teams": {t: {"name": n} for t, n in names.items()}}
    app.custom_ocr_regions = await database.get_ocr_regions(event)
    app.event_hub_positions = await database.get_hub_positions(event)
    config = {"tracking_backend": "onepass", "gallery_enabled": False, "event_lineup": False, "announcer": False,
              "robot_height_sidecar": False, "floor_fuel_track": False, "gdrive_upload": False, "hud_post_render": True}
    config.update(json.loads(a.config))
    start = time.monotonic()
    job = app.InferenceJob(uuid.uuid4().hex[:8], a.video, match_key=a.match, config=JobConfig(config))
    roster = (a.blue + a.red, a.blue, a.red) if a.blue and a.red else await app._load_db_roster(a.match)
    if roster is None:
        raise SystemExit("No roster for this match in the database")
    job.match_teams, job.match_blue_teams, job.match_red_teams = roster
    if not a.render:
        async def skip():
            job._replay_render_pending = False
        job._queue_hud_render = skip
    ready = time.monotonic()
    await job.process_video()
    end = time.monotonic()
    out = app.REPLAYS_DIR / job.job_id
    print(json.dumps({"job": job.job_id, "status": job.status, "error": job.error, "construct_s": round(ready - start, 1),
                      "process_s": round(end - ready, 1), "timings": job.timings, "files": sorted(p.name for p in out.glob("*"))}))
    if job.status != "completed":
        raise SystemExit(1)
    if a.score:
        from scripts.onepass.bench import dense
        from web.field.ground_truth import video_fingerprint

        meta = json.loads((out / "meta.json").read_text())
        print("scored from the saved replay:", json.dumps(dense(a.match, meta, job.video_fps, video_fingerprint(a.same_as or a.video))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("match")
    p.add_argument("video", type=Path)
    p.add_argument("--config", default="{}")
    p.add_argument("--render", action="store_true", help="Queue the HUD video too")
    p.add_argument("--score", action="store_true", help="Compare the saved replay with the hand labels")
    p.add_argument("--red", nargs=3, help="Line-up for a match the database does not have")
    p.add_argument("--blue", nargs=3)
    p.add_argument("--names", type=Path, help="JSON of team numbers and nicknames: announcers mostly use the nicknames")
    p.add_argument("--same-as", type=Path, help="The labelled recording this edited copy was made from, frame for frame")
    asyncio.run(run(p.parse_args()))
