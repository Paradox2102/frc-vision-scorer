"""No live Jarvis requests or SSH connections."""

import subprocess

import pytest

from deploy.runpod import jarvis


def offer(**changes):
    return dict(
        {
            "workload_type": "container",
            "vram": "24",
            "cpus_per_gpu": 16,
            "ram_per_gpu": 64,
            "spot_num_free_devices": 1,
            "effective_num_free_devices": 0,
            "spot_price": 0.29,
            "price_per_hour": 0.41,
        },
        **changes,
    )


def test_rate_filters_and_tie_break():
    rows = [
        offer(vram="16"),
        offer(ram_per_gpu=16),
        offer(spot_price=None),
        offer(workload_type="vm"),
        offer(spot_num_free_devices=0),
        offer(spot_price=0.30),
        offer(),
        offer(cpus_per_gpu=28),
    ]
    assert jarvis.offers(rows, False) == []
    assert jarvis.offers(rows, True) == [
        (0.29, rows[-1]),
        (0.29, rows[-2]),
        (0.30, rows[-3]),
    ]
    assert jarvis.offers([offer(effective_num_free_devices=1)], False)[0][0] == 0.41


def test_direct_ssh_only():
    inst = {
        "machine_id": 7,
        "status": "Running",
        "ssh_command": "ssh -o StrictHostKeyChecking=no root@192.0.2.1",
    }
    assert jarvis.endpoint(inst, 7) == "root@192.0.2.1"
    with pytest.raises(ValueError):
        jarvis.endpoint(inst, 8)
    with pytest.raises(ValueError):
        jarvis.endpoint(dict(inst, ssh_command="ssh root@192.0.2.1;echo"), 7)


@pytest.mark.parametrize("failure", ["timeout", "transfer", None])
def test_pause_on_all_exit_paths(monkeypatch, failure):
    events = []

    def run(cmd, **kwargs):
        events.append("run")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    def pull(*args):
        events.append("transfer")
        if failure == "transfer":
            raise OSError("transfer interrupted")

    monkeypatch.setattr(jarvis.subprocess, "run", run)
    monkeypatch.setattr(jarvis, "pull", pull)
    monkeypatch.setattr(jarvis, "pause", events.append)
    try:
        jarvis.run_match(7, ["ssh"], "2026cur_qm8", "baseline", 1)
    except (OSError, subprocess.TimeoutExpired):
        assert failure
    else:
        assert not failure
    assert events == (["run", 7] if failure == "timeout" else ["run", "transfer", 7])


def test_pause_verifies_provider_state(monkeypatch):
    calls = []
    responses = iter([{"status": "Running"}, {}, {"status": "Paused"}])

    def cli(*args):
        calls.append(args)
        return next(responses)

    monkeypatch.setattr(jarvis, "jl", cli)
    monkeypatch.setattr(jarvis.time, "sleep", lambda seconds: None)
    jarvis.pause(7)
    assert calls == [("get", 7), ("pause", 7, "--yes"), ("get", 7)]


@pytest.mark.parametrize("folder_name", ["videos", "test_footage"])
def test_import_local_replay(tmp_path, monkeypatch, folder_name):
    import json
    import sqlite3
    import tarfile

    from web.field.ground_truth import video_fingerprint

    monkeypatch.syspath_prepend(str(jarvis.ROOT / "deploy/runpod"))
    import swarm

    monkeypatch.setattr(swarm, "local_active_job", lambda: None)
    monkeypatch.setattr(jarvis, "ROOT", tmp_path)
    match = "2026cur_qm8"
    rid = "c1234567-1234-1234-1234-123456789abc"
    video = tmp_path / "data" / folder_name / "2026cur_qm8.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"test frames")
    remote = tmp_path / "remote"
    replay = remote / "web/replays" / rid
    replay.mkdir(parents=True)
    (replay / "meta.json").write_text("{}")
    (replay / "hud.mp4").write_bytes(b"render")
    run = remote / ".parallax-dev/runs/baseline"
    run.mkdir(parents=True)
    (run / "job.json").write_text(
        json.dumps({"status": "done", "job_id": rid, "match_key": match})
    )
    (run / "input.json").write_text(
        json.dumps({"match": match, "fingerprint": video_fingerprint(video)})
    )
    for directory in (remote, tmp_path):
        with sqlite3.connect(directory / "frc_scorer.db") as db:
            db.execute(
                "CREATE TABLE replays(id TEXT PRIMARY KEY, match_key TEXT, status TEXT, render_status TEXT, source_video_path TEXT)"
            )
            if directory == remote:
                db.execute(
                    "INSERT INTO replays VALUES(?, ?, 'complete', NULL, '/home/remote.mp4')",
                    (rid, match),
                )
    folder = tmp_path / ".parallax-dev/jarvis/baseline"
    folder.mkdir(parents=True)
    with tarfile.open(folder / "complete.tar", "w") as archive:
        archive.add(remote, arcname=".")
    video.write_bytes(b"wrong footage")
    with pytest.raises(ValueError, match="local recording"):
        jarvis.import_run("baseline")
    video.write_bytes(b"test frames")
    jarvis.import_run("baseline")
    with sqlite3.connect(tmp_path / "frc_scorer.db") as db:
        assert db.execute("SELECT id, source_video_path FROM replays").fetchall() == [
            (rid, str(video))
        ]
    assert (tmp_path / "web/replays" / rid / "hud.mp4").read_bytes() == b"render"
    assert (tmp_path / ".parallax-dev/runs/baseline/job.json").exists()
    with pytest.raises(ValueError, match="unused"):
        jarvis.import_run("baseline")


def test_reject_unsafe_archive(tmp_path):
    import tarfile

    path = tmp_path / "bad.tar"
    with tarfile.open(path, "w") as archive:
        archive.addfile(tarfile.TarInfo("../outside"))
    with pytest.raises(tarfile.FilterError):
        jarvis.extract(path, tmp_path / "unpacked")
    assert not (tmp_path / "outside").exists()


def test_pull_excludes_in_progress_render(tmp_path, monkeypatch):
    import json
    import sqlite3
    import sys
    import tarfile

    monkeypatch.setattr(jarvis, "ROOT", tmp_path)
    remote = tmp_path / "remote"
    match = "2026cur_qm8"
    rid = "c1234567-1234-1234-1234-123456789abc"
    run = remote / ".parallax-dev/runs/example"
    run.mkdir(parents=True)
    (run / "input.json").write_text("{}")
    (run / "job.json").write_text(
        json.dumps({"match_key": match, "status": "done", "job_id": rid})
    )
    with sqlite3.connect(remote / "frc_scorer.db") as db:
        db.execute("CREATE TABLE replays(id TEXT)")
    replay = remote / "web/replays" / rid
    replay.mkdir(parents=True)
    for filename in ["meta.json", "hud.render.mp4", "render.lock", "draw.jsonl.gz"]:
        (replay / filename).write_bytes(b"test")
    notes = remote / "data/announcer/2026cur/2026cur_qm8.json"
    notes.parent.mkdir(parents=True)
    notes.write_text("{}")
    python = remote / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    # Execute the actual remote commands in a temporary checkout, without SSH.
    monkeypatch.chdir(remote)
    monkeypatch.setenv("COPYFILE_DISABLE", "1")
    ssh = ["bash", "-c", r'bash -c "${1/\/home\/frc/.}"', "test"]
    jarvis.pull(ssh, match, "example")
    with tarfile.open(tmp_path / ".parallax-dev/jarvis/example/complete.tar") as tar:
        names = {item.name.split("/")[-1] for item in tar}
        assert names == {
            "input.json",
            "job.json",
            "meta.json",
            "draw.jsonl.gz",
            "frc_scorer.db",
            "2026cur_qm8.json",
        }


def test_vm_inventory_and_ssh_are_opt_in():
    vm = offer(workload_type="vm", effective_num_free_devices=1)
    assert not jarvis.offers([vm], False)
    assert jarvis.offers([vm, offer(effective_num_free_devices=2)], False, vm=True) == [
        (0.41, vm)
    ]
    row = {"machine_id": 7, "status": "Running", "ssh_command": "ssh cloud@192.0.2.3"}
    with pytest.raises(ValueError):
        jarvis.endpoint(row, 7)
    host = jarvis.endpoint(row, 7, vm=True)
    assert host == "cloud@192.0.2.3"
    assert (
        jarvis.remote_cmd(["ssh", host], "echo hi")[-1]
        == "sudo -n -H bash -c 'echo hi'"
    )
    for unsafe in (
        "nobody@192.0.2.3",
        "cloud@192.0.2.3;echo",
        "cloud@192.0.2.3 root@192.0.2.4",
    ):
        with pytest.raises(ValueError):
            jarvis.endpoint(dict(row, ssh_command="ssh " + unsafe), 7, vm=True)


def test_private_capture_sidecar_roundtrip(tmp_path, monkeypatch):
    import gzip
    import json
    import sqlite3
    import sys
    from pathlib import Path

    from deploy.runpod import capture_export as ce
    from web.field.calibration import CameraCalibration
    from web.field.hindsight import capture

    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    monkeypatch.setattr(jarvis, "ROOT", tmp_path)
    remote = tmp_path / "remote"
    remote.mkdir()
    monkeypatch.chdir(remote)
    monkeypatch.setenv("COPYFILE_DISABLE", "1")
    match = "2026test_qm1"
    rid = "c1234567-1234-1234-1234-123456789abc"
    run = Path(".parallax-dev/runs/example")
    bundle = Path(".parallax-dev/hindsight/captures") / rid
    uploads = Path("web/uploads")
    replay = Path("web/replays") / rid
    for path in (run, bundle, uploads, replay, Path(".venv/bin")):
        path.mkdir(parents=True)
    # Run with the test interpreter and its installed packages.
    wrapper = Path(".venv/bin/python")
    import shlex

    wrapper.write_text("#!/bin/sh\nexec " + shlex.quote(sys.executable) + ' "$@"\n')
    wrapper.chmod(0o700)
    with sqlite3.connect("frc_scorer.db") as db:
        db.execute("CREATE TABLE replays(id TEXT)")

    def save(path, value):
        path.write_text(json.dumps(value))

    save(
        run / "job.json",
        {
            "job_id": rid,
            "match_key": match,
            "status": "done",
            "wall_final_s": 8,
            "replay": {"red_teams": "[1,2,3]", "blue_teams": [4, 5, 6]},
            "config": {"hindsight_capture": True},
        },
    )
    save(run / "input.json", {})
    summary = {
        "calibration_version": "a",
        "corner_calibration": {
            "corner_left": {"status": "dropped"},
            "corner_right": {
                "status": "adopted",
                "segments": [{"version_id": "b"}, {"version_id": "c"}],
            },
        },
    }
    save(replay / "meta.json", {"summary": summary, "frames": [{"frame_num": 1}]})
    save(uploads / "composite_layout_2026test.json", {})
    hashes = {}
    for key, (view, version) in ce.epochs(summary).items():
        cal = CameraCalibration.from_json(
            {
                "image_size": [1920, 1080],
                "field_season": 2026,
                "rms_error": float(len(hashes)),
            }
        ).to_json()
        hashes[key] = capture.sha(capture.encode(cal))
        path = uploads / f"calibration_2026test_{view}__{version}.json"
        save(path, {"version_id": version, "calibration": cal})
    save(uploads / "calibration_2026test_corner_right__stale.json", {})
    update = {"frame": 1, "epochs": hashes}
    data = gzip.compress(
        b"\n".join(
            capture.encode({"kind": kind, "data": row})
            for kind, row in [("update", update), ("delivered", [{"frame_num": 1}])]
        )
    )
    (bundle / "00000.jsonl.gz").write_bytes(data)
    save(
        bundle / "manifest.json",
        {
            "id": rid,
            "match": match,
            "schema": capture.VERSION,
            "complete": True,
            "chunks": [
                {
                    "name": "00000.jsonl.gz",
                    "size": len(data),
                    "sha256": capture.sha(data),
                }
            ],
        },
    )
    ssh = ["bash", "-c", r'bash -c "${1/\/home\/frc/.}"', "test"]
    jarvis.pull(ssh, match, "example")
    archive = tmp_path / ".parallax-dev/jarvis/example/capture.tar"
    dest = tmp_path / "private"
    ce.unpack(archive, dest)
    assert len(ce.verify_epochs("2026test", summary, [update], dest / "uploads")) == 3
    assert not list(dest.rglob("*stale*"))
    assert capture.load_bundle(dest / "run/bundle")[1]["update"] == [update]
    from scripts import scouting_capture, whole_match_batch

    # Exercise the importer without private checkpoints or a real video.
    def inputs(entry, revision):
        meta = json.loads((Path(entry["run"]) / "meta.json").read_bytes())
        manifest = {
            "match": match,
            "roster": {str(i): "red" if i <= 3 else "blue" for i in range(1, 7)},
        }
        return meta, manifest, None, None, Path(entry["uploads"]), None, None

    monkeypatch.setattr(whole_match_batch, "inputs", inputs)
    monkeypatch.setattr(whole_match_batch, "source_revision", dict)
    imported = tmp_path / "imported"
    scouting_capture.import_sidecar(archive, tmp_path / "test.mp4", imported)
    assert (
        Path(json.loads((imported / "entry.json").read_text())["run"])
        == imported / "run"
    )
    assert json.loads((imported / (match + "-roster.json")).read_text())["red"] == [
        1,
        2,
        3,
    ]
    with pytest.raises(ValueError, match="fresh private"):
        scouting_capture.import_sidecar(archive, tmp_path / "test.mp4", imported)
    changed = archive.read_bytes().replace(b"2026test_qm1", b"2026test_qm2")
    archive.write_bytes(changed)
    with pytest.raises(ValueError, match="checksum"):
        ce.unpack(archive, tmp_path / "corrupt")
    hashes["corner_right~1"] = hashes["corner_right"]
    with pytest.raises(ValueError, match="hash mismatch"):
        ce.verify_epochs("2026test", summary, [update], uploads)
    path.unlink()
    with pytest.raises(ValueError, match="missing corner_right"):
        ce.verify_epochs("2026test", summary, [update], uploads)
    run.rename(run.with_name("missing"))
    jarvis.pull(ssh, match, "missing")
    folder = tmp_path / ".parallax-dev/jarvis/missing"
    assert (folder / "complete.tar").exists() and not (folder / "capture.tar").exists()
