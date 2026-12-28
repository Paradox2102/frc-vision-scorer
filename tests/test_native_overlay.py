"""Native replay renderer with real video and a packed SAM tensor fixture."""

import fcntl
import gzip
import json
import sqlite3
import subprocess
import time

import pytest

from tests.test_native_host import ROOT, native_server  # noqa: F401

URL = "/api/replays/overlay"
RENDER = URL + "/render?sam3_overlay=true"
WORKER = """
import base64, json, pathlib, sys
source = sys.stdin.buffer
n = 0
while line := source.readline():
    request = json.loads(line)
    w, h = request['width'], request['height']
    assert len(source.read(w*h*3)) == w*h*3
    assert request['op'] == 'sam_overlay'
    with open('prompts', 'a') as out:
        print(json.dumps(request), file=out)
    n += 1
    mode = pathlib.Path('mode').read_text()
    if n == 2 and mode == 'error':
        print(json.dumps({'error': 'simulated model failure'}), flush=True)
        continue
    planes = []
    for i, box in enumerate(request['options']['boxes']):
        data = bytearray((w*h+7)//8)
        if mode != 'empty':
            x, y, u, v = map(int, box)
            for r in range(y+3, v-3):
                for c in range(x+3, u-3):
                    k = r*w+c
                    data[k//8] |= 128 >> (k%8)
        planes.append({'id': i, 'bits': base64.b64encode(data).decode()})
    print(json.dumps({'width': w, 'height': h, 'masks': planes}), flush=True)
"""


@pytest.fixture
def replay(native_server, tmp_path):
    client, db = native_server
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data/field").symlink_to(ROOT / "data/field", target_is_directory=True)
    (tmp_path / "web/model_worker.py").write_text(WORKER)
    (tmp_path / "mode").write_text("ok")
    folder = tmp_path / "web/replays/overlay"
    folder.mkdir(parents=True)
    src = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
            "color=c=black:size=640x480:rate=5", "-frames:v", "4", "-c:v", "mpeg4", str(src),
        ],
        check=True, timeout=10,
    )
    boxes = [
        {"slot": "B1", "box": [-3.5, 30.25, 120, 148]},
        {"slot": "B2", "box": [180, 80, 220, 170]},
        {"slot": "B3", "box": [235, 90, 320, 160], "ghost": True},
        {"slot": "R1", "box": [335, 90, 385, 160]},
        {"slot": "R2", "box": [435, 160, 584, 335]},
        {"slot": "R3", "box": [380, 80, 415, 140]},
        {"slot": "R2", "box": [650, 40, 670, 50]},
    ]
    robots = [
        {"slot": slot, "alliance": "blue" if slot[0] == "B" else "red", "state": state}
        for slot, state in [
            ("B1", "visible"), ("B2", "coasting"), ("B3", "visible"),
            ("R1", "estimated"), ("R2", "visible"),
        ]
    ]
    with gzip.open(folder / "draw.jsonl.gz", "wt") as draw:
        for i in range(4):
            print(json.dumps({"frame_num": i, "i": i, "main": boxes}), file=draw)
    meta = {
        "status": "complete",
        "frames": [{"frame_num": i, "i": i, "robots": robots} for i in range(4)],
        "summary": {
            "fps": 5, "processing_ranges": [[0, 3]],
            "hud_static": {
                "field_season": "2026-rebuilt-welded",
                "overhead_height": 320, "main_crop": [21, 3, 568, 300],
                "flags": {"robot_mask": False, "robot_label": False, "bumper_band": False},
            },
        },
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    (folder / "hud.mp4").write_bytes(b"previous video")
    (folder / "thumb.jpg").write_bytes(b"previous thumb")
    (folder / "render.json").write_text(
        '{"replay_id":"overlay","orientation":{"status":"available"}}'
    )
    (folder / "floor_fuel.json.gz").write_bytes(gzip.compress(b'{"frames":[]}'))
    with sqlite3.connect(db) as con:
        con.execute(
            """INSERT INTO replays(id,status,render_status,source_video_path,meta_path,video_path,thumb_path)
            VALUES ('overlay','complete','rendered',?,?,?,?)""",
            (str(src), str(folder / "meta.json"), str(folder / "hud.mp4"), str(folder / "thumb.jpg")),
        )
    return client, db, folder


def wait_for_render(db, state):
    deadline = time.monotonic() + 15
    with sqlite3.connect(db) as con:
        while time.monotonic() < deadline:
            current, error = con.execute(
                "SELECT render_status,render_error FROM replays WHERE id='overlay'"
            ).fetchone()
            if current in {"render_failed", "rendered"}:
                assert current == state, (current, error)
                return error
            time.sleep(0.025)
        pytest.fail(f"render stuck in {current}: {error}")


def contents(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


def test_replay_overlay_and_standard_restore(replay, tmp_path):
    cv2 = pytest.importorskip("cv2")
    client, db, folder = replay
    original = contents(folder)
    assert client.post(URL + "/render?sam3_overlay=maybe").status_code == 422
    assert client.post(RENDER).json() == {"id": "overlay", "status": "queued"}
    assert wait_for_render(db, "rendered") is None
    info = client.get(URL).json()["replay_info"]["render_stats"]
    assert info["sam3_overlay_masks"] == 8 and info["frames"] == 4
    assert info["orientation"]["status"] == "unavailable"  # stale artifacts
    prompts = [json.loads(line) for line in (tmp_path / "prompts").read_text().splitlines()]
    assert len(prompts) == 4
    for row in prompts:
        assert [row["width"], row["height"]] == [568, 300]
        assert row["options"]["boxes"] == [[0, 30.25, 120, 148], [435, 160, 568, 300]]
    masked = cv2.imread(str(folder / "thumb.jpg"))
    assert int(masked[90, 55].max()) > 40  # recorded mask flag was off
    assert int(masked[90, 10].max()) < 10  # left of main crop
    assert client.post(URL + "/render").status_code == 200
    wait_for_render(db, "rendered")
    stats = client.get(URL).json()["replay_info"]["render_stats"]
    assert stats["sam3_overlay_masks"] == 0
    assert len((tmp_path / "prompts").read_text().splitlines()) == 4
    standard = cv2.imread(str(folder / "thumb.jpg"))
    assert int(standard[90, 55].max()) < 10
    for name in ["meta.json", "draw.jsonl.gz", "floor_fuel.json.gz"]:
        assert (folder / name).read_bytes() == original[name]


@pytest.mark.parametrize("mode", ["empty", "error", "db_failure"])
def test_failed_masks_keep_published_files(replay, tmp_path, mode):
    client, db, folder = replay
    (tmp_path / "mode").write_text(mode)
    if mode == "db_failure":
        with sqlite3.connect(db) as con:
            con.execute("""
                CREATE TRIGGER refuse_artifacts BEFORE UPDATE ON replays
                WHEN NEW.render_status='rendered'
                BEGIN SELECT RAISE(ABORT, 'cannot publish'); END
            """)
    original = contents(folder)
    assert client.post(RENDER).status_code == 200
    error = wait_for_render(db, "render_failed")
    assert {
        "empty": "No usable robot masks",
        "error": "simulated model failure",
        "db_failure": "cannot record render completion",
    }[mode] in error
    for name, data in original.items():
        assert (folder / name).read_bytes() == data


@pytest.mark.parametrize("native_server", [2], indirect=True)
def test_overlay_waits_for_gpu_and_rejects_duplicates(replay, tmp_path):
    client, db, _ = replay
    uploads = tmp_path / "web/uploads"
    uploads.mkdir(exist_ok=True)
    with (uploads / ".sam-phase.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        assert client.post(RENDER).status_code == 200
        assert client.post(URL + "/render").status_code == 409
        time.sleep(0.15)
        with sqlite3.connect(db) as con:
            assert con.execute("SELECT render_status FROM replays").fetchone() == ("queued",)
        assert not (tmp_path / "prompts").exists()
    wait_for_render(db, "rendered")
