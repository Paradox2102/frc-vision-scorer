"""Native worker setup and SSH dispatch on local fixtures with no provider."""

import json
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest

from deploy.runpod import profiles
from deploy.runpod.native_eval import launcher


def invoke(cwd, *args, env=None, ok=True):
    result = subprocess.run(
        [launcher(), *args],
        cwd=cwd,
        capture_output=True,
        timeout=15,
        text=True,
        env=env,
    )
    assert (result.returncode == 0) == ok, result
    return result


@pytest.mark.parametrize("mib", [24576, 40960, 65536, 112640])
@pytest.mark.parametrize("local", [True, False])
def test_bootstrap_profile_matches_admin(tmp_path, mib, local):
    path = tmp_path / "profile.env"
    tier = profiles.tier_for_vram(mib)
    args = ["pod-profile", "--vram-mib", str(mib), "--write-profile", path]
    if not local:
        args.append("--no-judge")
    for rung in [None, *profiles.ladder(tier)]:
        opts = ["--rung", rung.name.lower()] if rung else []
        invoke(tmp_path, *args, *opts, "--force")
        assert profiles.parse_env_file(path.read_text()) == profiles.profile_env(
            tier, rung, use_local_judge=local
        )
        assert path.stat().st_mode & 0o777 == 0o600
    path.write_text("# reviewed")
    invoke(tmp_path, *args)
    invoke(tmp_path, *args, "--rung", "R6", ok=False)
    assert path.read_text() == "# reviewed"


def test_detector_rejects_truncated_download_and_keeps_user_weights(tmp_path):
    curl = tmp_path / "curl"
    curl.write_text(
        """#!/bin/sh
echo called >>calls
while [ "$1" != --output ]; do shift; done
printf 'truncated' >"$2"
"""
    )
    curl.chmod(0o755)
    env = {"PATH": str(tmp_path)}
    r = invoke(tmp_path, "pod-detector", env=env, ok=False)
    assert "checksum" in r.stderr
    weights = tmp_path / "yolo26n.pt"
    assert not weights.exists() and not list(tmp_path.glob("*.tmp"))
    weights.write_bytes(b"local")
    invoke(tmp_path, "pod-detector", env=env)
    assert weights.read_bytes() == b"local"
    assert (tmp_path / "calls").read_text() == "called\n"


def test_live_snapshot_preserves_wal_and_rowid(tmp_path):
    path = tmp_path / "export's copy.db"
    invoke(tmp_path, "pod-snapshot", path, ok=False)
    assert not (tmp_path / "frc_scorer.db").exists()
    source = sqlite3.connect(tmp_path / "frc_scorer.db")
    try:
        source.executescript(
            "PRAGMA journal_mode=WAL; CREATE TABLE tracks(id); INSERT INTO tracks(rowid,id) VALUES(73,'q1');"
        )
        source.execute("INSERT INTO tracks VALUES('uncommitted')")
        invoke(tmp_path, "pod-snapshot", path)
        invoke(tmp_path, "pod-snapshot", path, ok=False)
        assert path.stat().st_mode & 0o777 == 0o600
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT rowid, id FROM tracks").fetchall() == [(73, "q1")]
        assert not list(tmp_path.glob("*.tmp"))
    finally:
        source.close()


@pytest.mark.parametrize("native", [False, True])
def test_job_dispatch_by_ref(tmp_path, native, monkeypatch):
    from deploy.runpod import runpod_cli as cli

    monkeypatch.setattr(cli, "POD_APP", str(tmp_path))
    for path in ["web/bench", "deploy/runpod"]:
        (tmp_path / path).mkdir(parents=True)
    (tmp_path / "deploy/runpod/pod_job.py").touch()
    if native:
        (tmp_path / "web/bench/pod_job.blood").touch()
    stub = tmp_path / "setsid"
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    log = tmp_path / "dir with spaces" / "log"
    job = log.with_suffix(".json")
    video = "a b'; exit 2; echo"
    cfg = {"sam3_track_fps": 10}
    cmd = cli.pod_job_command(
        video=video,
        match_key="m",
        event="e",
        label="l",
        config=cfg,
        out=str(job),
        log=str(log),
    )
    env = dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin")
    result = subprocess.check_output(["sh", "-ec", cmd], env=env, text=True)
    assert result.strip() == "started"
    argv = log.read_text().splitlines()
    assert argv[:2] == ["-f", "nohup"]
    assert argv[2:4] == (
        ["./parallax", "pod-job"]
        if native
        else [".venv/bin/python", "deploy/runpod/pod_job.py"]
    )
    assert argv[4:6] == ["--video", video] and argv[-2:] == ["--out", str(job)]
    assert json.loads(argv[argv.index("--config-json") + 1]) == cfg
