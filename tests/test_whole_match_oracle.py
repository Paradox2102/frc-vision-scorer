"""Compare the published Blood replay against the pinned offline delivery code.

Run via tests/with-reference.sh. Two otherwise identical deterministic jobs
supply the live input and solved output. Validate the captured tracker evidence
for both jobs before using any live label to calculate the expected result.
"""

import gzip
import json
import shutil
import sqlite3
import subprocess

from tests.test_native_host import native_server  # noqa: F401
from tests.test_native_launcher import BIN
from tests.test_native_whole_match import whole_fixture


def run_sample(client, root, clip, solved):
    config = {
        "team_reader": "local",
        "window_labels": False,
        "robot_orientation": False,
        "hud_post_render": True,
        "floor_fuel_track": False,
        "selective_app_weight": 0.0,
        "gdrive_upload": False,
        "gdrive_upload_video": False,
        "hindsight_capture": True,
        "whole_match": solved,
    }
    out = root / ("solved.json" if solved else "live.json")
    result = subprocess.run(
        [
            BIN,
            "pod-job",
            "--loaded-event",
            "--no-profile",
            "--video",
            clip,
            "--match-key",
            "2026sim_qm8",
            "--event",
            "2026sim",
            "--host",
            f"127.0.0.1:{client.base_url.port}",
            "--out",
            out,
            "--config-json",
            json.dumps(config),
            "--final-timeout",
            "12",
        ],
        env={"PATH": "/usr/bin:/bin", "HOME": str(root)},
        cwd=root,
        capture_output=True,
        check=False,
        timeout=40,
    )
    job = json.loads(out.read_bytes()) if out.is_file() else {}
    assert result.returncode == 0, (result.stderr, job)
    return root / "web/replays" / job["job_id"]


def updates(root, replay):
    capture = root / ".parallax-dev/hindsight/captures" / replay.name
    manifest = json.loads((capture / "manifest.json").read_bytes())
    assert manifest["complete"] and manifest["id"] == replay.name
    trace = []
    for chunk in manifest["chunks"]:
        with gzip.open(capture / chunk["name"]) as src:
            for row in map(json.loads, src):
                if row["kind"] != "update":
                    continue
                update = row["data"]
                trace.append(
                    {
                        "frame": update["frame"],
                        "det_to_slot": update["assigned"],
                        "fused": [
                            {
                                "pos": d["pos"],
                                "color": d["color"],
                                "has_main_box": bool(d["box"]),
                            }
                            for d in update["dets"]
                        ],
                    }
                )
    return trace


def draws(folder):
    with gzip.open(folder / "draw.jsonl.gz") as src:
        return list(map(json.loads, src))


def test_whole_match_delivery_oracle(tmp_path, native_server):  # noqa: F811
    import numpy as np
    from web.field.hindsight import delivery, whole_match

    client, db = native_server
    clip = whole_fixture(client, db, tmp_path)
    # Make the only detected robot belong to B2. The live track occupies
    # B1, so failing to move a box, label, segment or radar point is observable.
    path = tmp_path / "data/local_events/2026sim.json"
    event = json.loads(path.read_bytes())
    event["matches"][0]["alliances"]["blue"]["team_keys"] = [
        "frc6773",
        "frc3128",
        "frc254",
    ]
    path.write_text(json.dumps(event))
    client.post(
        "/api/event/load", json={"url": "https://www.thebluealliance.com/event/2026sim"}
    ).raise_for_status()
    live = run_sample(client, tmp_path, clip, False)
    solved = run_sample(client, tmp_path, clip, True)
    assert live != solved
    baseline = json.loads((live / "meta.json").read_bytes())
    final = json.loads((solved / "meta.json").read_bytes())
    sidecar = json.loads((solved / "whole_match.json").read_bytes())
    summary = final["summary"]
    assert summary["whole_match"]["status"] == "complete"
    assert summary["path_source"] == "whole_match"
    assert "path_source" not in baseline["summary"]
    assert summary["periods"] == baseline["summary"]["periods"]
    assert sidecar["summary"]["replay_id"] == solved.name
    trace = updates(tmp_path, solved)
    assert trace == updates(tmp_path, live)
    assert len(trace) == len(sidecar["frames"]) == 12

    with sqlite3.connect(db) as conn:
        blue, red = conn.execute(
            "SELECT blue_teams, red_teams FROM replays WHERE id = ?", (solved.name,)
        ).fetchone()
        roster = {
            team: color
            for color, teams in (("blue", blue), ("red", red))
            for team in json.loads(teams)
        }
        records = conn.execute(
            "SELECT slot, start_frame, end_frame, team_number, source, score, confirmed "
            "FROM match_robot_identity_segment WHERE job_id = ? ORDER BY slot, start_frame",
            (solved.name,),
        ).fetchall()
    assert roster == summary["whole_match"]["roster"]
    # Each of the two fixture cameras reads the same bumper at image point
    # (120, 160). The homography converts pixels to metres at 0.025 m/px.
    # S4 returns the same unit vector for each main-camera crop.
    projected = {
        u["frame"]: [
            {
                "xy": [3.0, 4.0],
                "view": view,
                "team": "3128",
                "exact": True,
                "confidence": 0.98,
                "color": "blue",
                "ref": 2 * i + j,
            }
            for j, view in enumerate(("main", "corner_left"))
        ]
        for i, u in enumerate(trace)
    }
    packed = {
        "keys": np.array([[u["frame"], 0] for u in trace]),
        "vectors": np.array([[1.0, 0.0]] * len(trace), dtype=np.float32),
    }
    assert summary["whole_match"]["panels"] == sum(map(len, projected.values()))
    assert summary["whole_match"]["embeddings"] == len(packed["keys"])
    baseline["summary"].setdefault("output_center_push", {})
    fps = sidecar["summary"]["source_fps"]
    solution = whole_match.solve(baseline, trace, roster, fps, packed, projected)
    assert solution["frames"] == sidecar["frames"]
    for key, value in solution["summary"].items():
        assert value == sidecar["summary"][key]
    expected = delivery.build(
        baseline["frames"],
        baseline["events"],
        sidecar["frames"],
        trace,
        roster,
        summary["periods"],
        fps,
    )
    (first,) = expected.frames[0]["robots"]
    assert first["slot"] == "B2" and first["tracking_slot"] == "B1"
    assert expected.frames == final["frames"]
    assert expected.events == final["events"]
    assert expected.auto == summary["autonomous_paths"]
    assert expected.labels == summary["slot_labels"]
    assert expected.robots == summary["robots"]
    assert records == [
        (
            slot,
            seg["start_frame"],
            seg["end_frame"],
            seg["team_number"],
            seg["source"],
            seg["score"],
            seg["confirmed"],
        )
        for slot, spans in sorted(expected.segments.items())
        for seg in spans
    ]
    oracle = tmp_path / "expected"
    oracle.mkdir()
    shutil.copyfile(live / "draw.jsonl.gz", oracle / "draw.jsonl.gz")
    delivery.remap_draw(oracle, expected.frames)
    assert draws(oracle) == draws(solved)
