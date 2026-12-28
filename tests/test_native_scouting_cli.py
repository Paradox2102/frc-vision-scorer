"""Compare offline native exports with the live report API. No Drive requests."""

import json
import shutil
import sqlite3
import subprocess

import pytest

from tests.test_native_host import HOST, load_fixture, native_server  # noqa: F401

EVENT = "2026sim"
BASE = f"/api/scouting/{EVENT}"


def run_cli(tmp_path, *args, code=0):
    result = subprocess.run(
        [HOST, *args],
        cwd=tmp_path,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "FRC_PORT": "0",
            "FRC_HOST": "127.0.0.1",
            "PYTEST_CURRENT_TEST": "no-rclone",
            "PARALLAX_DB_PATH": str(tmp_path / "matches.db"),
        },
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == code, result
    return result


@pytest.fixture
def imported(native_server, tmp_path):
    client, db = native_server
    load_fixture(client, tmp_path)
    meta = {
        "summary": {
            "periods": [
                {
                    "label": "auto",
                    "start_frame": 0,
                    "end_frame": 200,
                    "start_seconds": 20,
                    "end_seconds": 0,
                }
            ]
        },
        "frames": [
            {
                "frame_num": f,
                "robots": [{"team_number": "3128", "field_pos": [1 + f / 100, 3]}],
            }
            for f in range(100)
        ],
    }
    for replay in ("eight", "ten"):
        folder = tmp_path / "web/replays" / replay
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps(meta))
        (folder / "hud.mp4").write_bytes(b"fixture")
    root = tmp_path / "other checkout"
    root.mkdir()
    with sqlite3.connect(db) as connection:
        connection.execute(
            "INSERT INTO matches(event_id,tba_match_key,comp_level,match_number) "
            "SELECT event_id,'2026sim_qm10','qm',10 FROM matches WHERE tba_match_key='2026sim_qm8'"
        )
        connection.execute(
            "INSERT INTO match_robots(match_id,alliance,position,team_number) "
            "SELECT id,'blue',1,3128 FROM matches WHERE tba_match_key='2026sim_qm10'"
        )
        connection.executemany(
            "INSERT INTO replays(id,event_key,match_key,created_at,meta_path,status,render_status) "
            "VALUES (?,'2026sim',?,?,?,'complete',?)",
            [
                ("eight", "2026sim_qm8", "2026-01-01", "web/replays/eight/meta.json", "queued"),
                ("newer", "2026sim_qm8", "2026-01-02", "missing.json", "rendered"),
                ("ten", "2026sim_qm10", "2026-01-01", "old-machine/ten/meta.json", "rendered"),
                ("skip", "2026sim_qm5", "2026-01-01", "missing.json", None),
            ],
        )
        connection.commit()
        with sqlite3.connect(root / "frc_scorer.db") as dest:
            connection.backup(dest)
    shutil.copytree(tmp_path / "web/replays", root / "web/replays")
    (root / ".env").write_text("GDRIVE_RCLONE_REMOTE=fixture:archive\n")
    (tmp_path / ".env").write_text("GDRIVE_RCLONE_REMOTE=wrong:\n")
    return client, root


def comparable(report):
    report.pop("generated_at")
    for row in report.get("envelopes", []):
        row.pop("generated_at")
    return report


def test_compact_event_and_separate_full_matches(imported, tmp_path):
    client, root = imported
    expected = client.get(f"{BASE}/export?paths=false").json()
    match = client.get(f"{BASE}/match/2026sim_qm8").json()
    # Neither the invoking directory nor its configured DB should win over --root.
    with sqlite3.connect(tmp_path / "matches.db") as connection:
        connection.execute("DELETE FROM replays")
    result = run_cli(tmp_path, "export", "--root", root, EVENT, "--no-paths", "--per-match")
    folder = root / "data/exports"
    content = (folder / f"{EVENT}_scouting_export.json").read_text()
    assert "\n" not in content
    data = json.loads(content)
    assert comparable(data) == comparable(expected)
    assert [row["replay_id"] for row in data["matches"]] == ["eight", "ten"]
    assert "robots" not in data["matches"][0]
    assert "2 matches" in result.stdout and "1 skipped" in result.stdout
    assert "2 match files" in result.stdout and not (tmp_path / "data/exports").exists()
    separate = folder / f"{EVENT}_matches"
    assert sorted(p.stem for p in separate.glob("*.json")) == ["2026sim_qm10", "2026sim_qm8"]
    single = json.loads((separate / "2026sim_qm8.json").read_text())
    assert comparable(single) == comparable(match)
    assert single["match"]["robots"]


def test_explicit_output_paths_and_indent(imported, tmp_path):
    client, _ = imported
    run_cli(
        tmp_path, "export", EVENT, "--indent=4", "--out", "custom/data.json",
        "--per-match", "custom/single",
    )
    content = (tmp_path / "custom/data.json").read_text()
    assert '\n    "' in content
    assert comparable(json.loads(content)) == comparable(client.get(f"{BASE}/export").json())
    assert (tmp_path / "custom/single/2026sim_qm10.json").is_file()


def test_drive_plan_sorted_filtered_no_network(imported, tmp_path):
    _, root = imported
    result = run_cli(tmp_path, "upload", f"--root={root}", EVENT, "--dry-run")
    lines = result.stdout.splitlines()
    assert "would upload 3 file(s) to fixture:archive/" in lines[0]
    assert [line.split() for line in lines[1:]] == [
        ["match", "2026sim/2026sim_matches/2026sim_qm8.json"],
        ["match", "2026sim/2026sim_matches/2026sim_qm10.json"],
        ["event", "export", "2026sim/2026sim_scouting_export.json"],
    ]
    result = run_cli(
        tmp_path, "upload", "--root", root, EVENT, "--match", "2026sim_qm8",
        "--video-match", "2026sim_qm10", "--match=2026sim_qm10", "--dry-run",
    )
    assert "would upload 4 file(s)" in result.stdout
    assert "video        2026sim/videos/2026sim_qm10.mp4" in result.stdout
    assert "skip video" not in result.stdout
    result = run_cli(
        tmp_path, "upload", EVENT, "--match", "2026sim_qm8", "--video", "--no-event-export",
        "--dry-run", "--root", root,
    )
    assert "skip video 2026sim_qm8: HUD render queued" in result.stdout
    assert "would upload 1 file(s)" in result.stdout
    assert "scouting_export" not in result.stdout and "qm10" not in result.stdout


def test_unusable_and_unknown_match_reported_together(imported, tmp_path):
    _, root = imported
    result = run_cli(
        tmp_path, "upload", EVENT, "--match", "2026sim_qm5", "--video-match", "2026sim_qm9",
        "--dry-run", "--root", root, code=1,
    )
    assert "'2026sim_qm5' in 2026sim (no readable meta.json)" in result.stderr
    assert "no analysed match '2026sim_qm9'" in result.stderr
    assert not result.stdout


def test_offline_errors_and_help(tmp_path):
    result = run_cli(tmp_path, "upload", "--check", code=1)
    assert "GDRIVE_FOLDER_ID not set" in result.stderr
    assert "event_key is required" in run_cli(tmp_path, "upload", "--dry-run", code=2).stderr
    assert "Invalid event" in run_cli(tmp_path, "export", "../escape", code=2).stderr
    assert "Cannot open replay database" in run_cli(tmp_path, "export", EVENT, code=1).stderr
    assert not (tmp_path / "matches.db").exists()
    for action in ["export", "upload"]:
        assert "--root" in run_cli(tmp_path, action, "--help").stdout


def test_video_plan_uses_recorded_path_and_checks_disk(imported, tmp_path):
    _, root = imported
    (root / "web/replays/ten/hud.mp4").unlink()
    path = root / "saved display.mp4"
    path.write_bytes(b"fixture")
    with sqlite3.connect(root / "frc_scorer.db") as db:
        db.execute(
            "UPDATE replays SET video_path=?, render_status=NULL WHERE id='ten'",
            (path.name,),
        )
    args = ("upload", EVENT, "--root", root, "--video-match", "2026sim_qm10", "--dry-run")
    result = run_cli(tmp_path, *args)
    assert "video        2026sim/videos/2026sim_qm10.mp4" in result.stdout
    assert "qm8" not in result.stdout
    path.unlink()
    result = run_cli(tmp_path, *args)
    assert "skip video 2026sim_qm10: no hud.mp4 for replay ten" in result.stdout
    assert "would upload 2 file(s)" in result.stdout
    assert "2026sim/videos" not in result.stdout


def test_invalid_output_directory_does_not_replace_existing_file(imported, tmp_path):
    _, root = imported
    protected = root / "occupied"
    protected.write_text("keep me")
    result = run_cli(
        tmp_path, "export", EVENT, "--root", root, "--out", "occupied/event.json", code=1,
    )
    assert "Cannot" in result.stderr
    assert protected.read_text() == "keep me"
