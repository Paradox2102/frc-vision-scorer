"""Two calibrated panels through the native host, model pipes, solver and renderer."""

import gzip
import json
import shutil
import sqlite3
import subprocess

import pytest

from tests.test_native_host import load_fixture, native_server  # noqa: F401
from tests.test_native_launcher import BIN, ROOT
from tests.test_native_views import make_bench_views


def whole_fixture(client, db, root, *, missing=False):
    (root / "frc_scorer.db").symlink_to(db)
    assets = root / "inputs"
    assets.mkdir()
    clip = make_bench_views(assets, ROOT)
    for directory in assets.iterdir():
        if directory.is_dir():
            shutil.copytree(
                directory, root / directory.name, symlinks=True, dirs_exist_ok=True
            )

    load_fixture(client, root)
    local = root / "data/local_events/2026sim.json"
    data = json.loads(local.read_text())
    data["matches"][0]["alliances"]["blue"]["team_keys"].append("frc254")
    local.write_text(json.dumps(data))
    client.post(
        "/api/event/load", json={"url": "https://www.thebluealliance.com/event/2026sim"}
    ).raise_for_status()
    if not missing:
        (root / "data/teacher/models/s1_digits.pt").touch()
    model = root / "runs/train/frc_bumpers_2026cur_v3/weights/best.pt"
    model.parent.mkdir(parents=True)
    model.touch()
    worker = root / "web/model_worker.py"
    worker.write_text(
        worker.read_text().replace(
            "    if op=='detect':",
            """    if op=='detect' and q['options'].get('batch_rows'):
        result={'names':{'0':'blue_bumper'},'batch_boxes':[
            [[80,135,160,185,.98,0]] for _ in range(q['options']['batch_rows'])]}
    elif op=='digit_spec':
        result={'spec':{'rules':{'plain':{'mode':'softmax','t_p':0.7,'t_m':0.4}},
                        'use_colour':False, 'lam':0., 'trim':0.}}
    elif op=='digit_scores':
        teams=q['options']['teams']
        assert q['options']['decode'] and teams==['1','2','3','254','3128','6773'],teams
        result={'logp':[[-20,-20,-20,-20,0,-20]]*(h//32),'digit_ids':[[4,2,3,9,0]]*(h//32),'bias':[0.]*6}
    elif op=='detect':""",
        )
    )
    return clip


@pytest.mark.parametrize("missing", [False, True])
def test_whole_match_replay(tmp_path, native_server, missing):  # noqa: F811
    client, db = native_server
    clip = whole_fixture(client, db, tmp_path, missing=missing)
    cfg = {
        "team_reader": "local",
        "window_labels": False,
        "robot_orientation": False,
        "hud_post_render": True,
        "floor_fuel_track": False,
        "selective_app_weight": 0.0,
        "gdrive_upload": False,
        "gdrive_upload_video": False,
    }
    if missing:
        cfg["whole_match"] = True  # Explicitly require it for the benchmark.
    out = tmp_path / "job.json"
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
            json.dumps(cfg),
            "--final-timeout",
            "12",
        ],
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
        cwd=tmp_path,
        capture_output=True,
        check=False,
        timeout=40,
    )
    record = json.loads(out.read_text()) if out.is_file() else {}
    if missing:
        assert result.returncode != 0 and "whole-match" in record["error"]
    else:
        assert result.returncode == 0, (result.stderr, record)
    job = record["job_id"]
    url = f"/api/replays/{job}/download/data"
    replay = client.get(url).json()
    saved = client.get(url + "?whole_match=true")
    summary = replay["summary"]
    assert summary["tracking_backend_used"] == "detector"
    assert summary["timings"]["detector_tracking"] > 0
    calls = [
        json.loads(line)[1]
        for line in (tmp_path / "calls.jsonl").read_text().splitlines()
    ]
    assert not any(op.startswith("sam_") for op in calls)
    info = summary["whole_match"]
    folder = tmp_path / "web/replays" / job
    assert (folder / "hud.mp4").stat().st_size > 0
    with gzip.open(folder / "draw.jsonl.gz") as source:
        draw = [json.loads(line) for line in source]
    assert len(draw) == len(replay["frames"]) == 12
    if missing:
        assert info["status"] == "failed" and "S1 digit" in info["error"], info
        assert any(
            e.get("component") == "whole_match" for e in summary["degradation_warnings"]
        )
        assert saved.status_code == 404 and "path_source" not in summary
        assert not (folder / "whole_match.json").exists()
        assert "path_segment" not in replay["frames"][0]["robots"][0]
        return
    assert info["status"] == "complete", info
    assert info["panels"] == 24 and info["embeddings"] == info["visible"] == 12
    assert calls.count("digit_scores") == 4
    assert summary["path_source"] == "whole_match"
    assert (
        saved.status_code == 200
        and "whole_match.json" in saved.headers["content-disposition"]
    )
    solution = saved.json()
    assert solution["summary"]["whole_match"] == info
    assert solution["summary"]["source_fps"] == 6
    assert solution["summary"]["replay_id"] == job
    for frame, raw, line in zip(
        replay["frames"], solution["frames"], draw, strict=True
    ):
        (robot,) = frame["robots"]
        assert robot["slot"] == "B1" and robot["team_number"] == "3128"
        assert robot["path_segment"] == raw["robots"][0]["slot"]
        assert robot["field_pos"] == raw["robots"][0]["field_pos"]
        assert robot["tracking_slot"] and line["radar"][0]["slot"] == "B1"
        assert line["main"][0]["slot"] == "B1"
    with sqlite3.connect(db) as conn:
        ids = conn.execute(
            "select slot,team_number,source from match_robot_identity where job_id=? order by slot",
            (job,),
        ).fetchall()
        assert len(ids) == 6 and ids[0] == (0, "3128", "whole_match")
        assert conn.execute(
            "select start_frame,end_frame,team_number from match_robot_identity_segment where job_id=?",
            (job,),
        ).fetchall() == [(0, 11, "3128")]
        order = conn.execute(
            "select blue_teams from replays where id=?", (job,)
        ).fetchone()[0]
        assert json.loads(order) == ["3128", "6773", "254"]
