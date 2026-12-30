"""Offline offer selection. Provider methods other than rates are never needed."""

import argparse
import json
import subprocess
import sys

import pytest

from deploy.runpod import gpu_plan as gpu
from deploy.runpod import training_times
from launcher import dev
from launcher.dev import add_commands


def plan(*args):
    parser = argparse.ArgumentParser()
    add_commands(parser)
    return gpu.plan(parser.parse_args(["gpu", *args]))


@pytest.fixture(autouse=True)
def inventory(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "ROOT", tmp_path)

    def offer(provider, name, memory, rate, **extra):
        return {
            "provider": gpu.NAMES[provider],
            "gpu": name,
            "region": "test",
            "currency": "USD",
            "rate": rate,
            "vram": memory,
            "available": 1,
            "spot": False,
        } | extra

    jarvis = [
        offer("jarvis", "L4", 24, 0.45),
        offer("jarvis", "A100", 40, 0.30, spot=True),
        offer("jarvis", "A100", 80, 0.10, available=0),
        offer("jarvis", "H100", 80, 0.12, currency="INR"),
    ]
    cloud = [offer("lambda", "A6000", 48, 1.09, sku="gpu_1x_a6000")]
    monkeypatch.setattr(gpu.lambda_cloud, "token", lambda: "fixture")
    monkeypatch.setattr(gpu.PROVIDERS["Jarvis Labs"], "rates", lambda: jarvis)
    monkeypatch.setattr(gpu.PROVIDERS["Lambda Cloud"], "rates", lambda: cloud)
    for provider in ("Vast.ai", "RunPod"):
        monkeypatch.setattr(gpu.PROVIDERS[provider], "rates", list)
    return jarvis, cloud


def test_limits_and_workload_defaults(inventory):
    assert plan("inference")["recommendation"]["gpu"] == "L4"
    assert plan("evaluation", "--allow-spot")["recommendation"]["spot"]
    assert plan("training")["recommendation"]["gpu"] == "A6000"
    assert not plan("training", "--max-hourly", "1")["offers"]
    assert not plan("training", "--min-vram", "80")["offers"]
    assert not plan("training", "--provider", "jarvis")["offers"]
    with pytest.raises(ValueError):
        plan("training", "--max-hourly", "nan")


def test_override_and_failure_isolation(monkeypatch):
    def fail():
        raise subprocess.CalledProcessError(1, ["sensitive"])

    monkeypatch.setattr(gpu.PROVIDERS["Jarvis Labs"], "rates", fail)
    assert list(plan("inference", "--provider", "lambda")["providers"]) == ["lambda"]
    result = plan("inference")
    assert "sensitive" not in str(result)
    assert result["recommendation"]["provider"] == "Lambda Cloud"
    monkeypatch.setattr(gpu.lambda_cloud, "token", lambda: "")
    assert not plan("evaluation", "--provider", "lambda")["recommendation"]


def test_comparable_cost_and_speed():
    measured = ["--seconds", "lambda/gpu_1x_a6000/48=600"]
    assert plan("evaluation", *measured)["basis"] == "usd"
    assert (
        plan("evaluation", *measured, "--goal", "speed")["recommendation"]["gpu"]
        == "A6000"
    )
    assert not plan("training", "--goal", "speed")["recommendation"]
    result = plan("evaluation", *measured, "--seconds", "jarvis/L4/24=3600")
    assert result["basis"] == "usd"
    assert result["recommendation"]["usd"] == pytest.approx(1.09 / 6)
    with pytest.raises(ValueError):
        plan("training", "--seconds", "gpu=inf")


def test_match_history(monkeypatch, inventory, tmp_path):
    job = {
        "stage": "Complete",
        "match": "2026cur_qm8",
        "config": {},
        "offer": inventory[0][0],
        "rental_start": 100,
        "released": 200,
    }
    monkeypatch.setattr(gpu, "ROOT", tmp_path)
    for index, sample in enumerate(
        [
            job,
            dict(job, released=300),
            dict(
                job,
                released=450,
                config={
                    "tracking_backend": "sam3",
                    "auto_period_only": False,
                    "field_wireframe_overlay": False,
                    "parallel_analysis": False,
                },
            ),
            dict(job, released=600, config={"tracking_backend": "detector"}),
            dict(
                job,
                released=600,
                config={"tracking_backend": "sam3", "parallel_analysis": True},
            ),
            dict(job, stage="Failed"),
            dict(job, analysis_mode="batch"),
            dict(job, tasks=[{"match": "2026cur_qm8"}, {"match": "2026cur_qm9"}]),
            dict(job, match="2026cur_qm9"),
            dict(job, config={"auto_period_only": True}),
        ]
    ):
        folder = tmp_path / ".parallax-dev/cloud" / str(index)
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps(sample))
    result = plan("inference", "--match", job["match"], "--goal", "speed")
    assert result["recommendation"]["seconds"] == 200
    with pytest.raises(ValueError):
        plan("training", "--match", job["match"])


def save_job(root, name, offer, seconds, **changes):
    path = root / ".parallax-dev/cloud" / name / "job.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "stage": "Complete",
                "match": "2026cur_qm8",
                "config": {},
                "offer": offer,
                "rental_start": 100,
                "released": 100 + seconds,
                **changes,
            }
        )
    )


@pytest.fixture
def linked(tmp_path):
    first, fresh = tmp_path / "initial repo", tmp_path / "fresh checkout"
    subprocess.run(["git", "init", "-q", first], check=True)

    def git(*args):
        subprocess.run(
            [
                "git",
                "-C",
                first,
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.org",
                "-c",
                "commit.gpgSign=false",
                *args,
            ],
            check=True,
        )

    git("commit", "--allow-empty", "-qm", "initial")
    git("worktree", "add", "--detach", "-q", fresh)
    return first, fresh


def test_linked_checkouts_share_cost_history(inventory, linked, monkeypatch):
    first, fresh = linked
    monkeypatch.setattr(gpu, "ROOT", fresh)
    jarvis, cloud = inventory
    save_job(first, "slow", jarvis[0], 3600)
    save_job(first, "fast", cloud[0], 600, id="unique")
    save_job(fresh, "copy", cloud[0], 600, id="unique")
    save_job(first, "second", cloud[0], 1200)
    save_job(first, "shared", jarvis[0], 1, tasks=[{}, {}])
    save_job(first, "invalid", jarvis[0], -1)
    save_job(first, "bad", jarvis[0], float("nan"))
    save_job(first, "broken", jarvis[0], 100)
    (first / ".parallax-dev/cloud/broken/job.json").write_text("{")
    for workload in ("inference", "evaluation"):
        result = plan(workload, "--allow-spot")
        assert result["basis"] == "usd"
        best = result["recommendation"]
        assert best["gpu"] == "A6000" and best["history_samples"] == 2
        assert best["seconds"] == 900 and best["usd"] == pytest.approx(1.09 / 4)
        assert result["offers"][1]["history_samples"] == 1
        assert result["offers"][-1]["usd"] is None
    assert plan("inference", "--match", "2026cur_qm9")["basis"] == "rate"
    assert plan("training")["basis"] == "rate"
    override = plan("inference", "--seconds", "jarvis/L4/24=100")["recommendation"]
    assert override["gpu"] == "L4" and override["history_samples"] == 0
    assert not (fresh / ".parallax-dev/cloud/slow").exists()


def test_training_and_missing_git(inventory, tmp_path, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(gpu.subprocess, "check_output", unavailable)
    save_job(tmp_path, "train", inventory[1][0], 500, workload="training")
    save_job(
        tmp_path,
        "model",
        inventory[1][0],
        950,
        workload="training",
        training_profile="model-b",
    )
    assert plan("training")["recommendation"]["seconds"] == 500
    assert (
        plan("training", "--training-profile", "model-b")["recommendation"]["seconds"]
        == 950
    )
    assert plan("inference")["basis"] == "rate"
    with pytest.raises(ValueError):
        plan("inference", "--training-profile", "model-b")


def train(device, *cmd, profile=None):
    parser = argparse.ArgumentParser()
    add_commands(parser)
    argv = ["train", "--device", device]
    if profile is not None:
        argv.extend(["--training-profile", profile])
    argv.extend(["--", sys.executable, "-c", *cmd])
    return dev.dispatch(parser.parse_args(argv), argv)


def test_training_cost_survives_worktree_removal(linked, monkeypatch):
    first, fresh = linked
    monkeypatch.setattr(dev, "ROOT", fresh)
    monkeypatch.setattr(gpu, "ROOT", first)
    ticks = iter([0, 3600, 4000, 4600, 5000, 6200, 7000, 7100])
    monkeypatch.setattr(training_times, "monotonic", lambda: next(ticks))
    args = ["training", "--min-vram", "24", "--training-profile", "s4-v1"]
    assert plan(*args)["recommendation"]["gpu"] == "L4"
    for device in ["jarvis/L4/24", "lambda/gpu_1x_a6000/48", "lambda/gpu_1x_a6000/48"]:
        assert (
            train(
                device,
                "import sys; assert sys.argv[1:] == ['--model', 'private value']",
                "--model",
                "private value",
                profile="s4-v1",
            )
            == 0
        )
    assert train("jarvis/L4/24", "pass") == 0
    folder = training_times.directory(fresh)
    assert folder == training_times.directory(first)
    subprocess.run(["git", "-C", first, "worktree", "remove", fresh], check=True)
    records = list(folder.glob("*.json"))
    assert len(records) == 4
    for path in records:
        assert path.stat().st_mode & 0o077 == 0
        assert set(json.loads(path.read_text())) == {
            "device",
            "training_profile",
            "seconds",
        }
        assert "private value" not in path.read_text()
    (folder / "incomplete.json").write_text("{")
    (folder / "bad.json").write_text(
        json.dumps(
            {"device": "jarvis/L4/24", "seconds": -5, "training_profile": "s4-v1"}
        )
    )
    result = plan(*args)
    assert result["basis"] == "usd"
    best = result["recommendation"]
    assert best["gpu"] == "A6000" and best["history_samples"] == 2
    assert best["seconds"] == 900 and best["usd"] == pytest.approx(1.09 / 4)
    assert plan(*args, "--seconds", "jarvis/L4/24=50")["recommendation"]["gpu"] == "L4"
    assert plan("training", "--training-profile", "s4-v2")["basis"] == "rate"
    assert plan("training", "--min-vram", "24")["recommendation"]["seconds"] == 100
    assert plan("inference")["basis"] == "rate"


def test_failed_training_is_not_measured(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    monkeypatch.setattr(dev, "ROOT", tmp_path)
    assert train("jarvis/L4/24", "raise SystemExit(7)") == 7
    with pytest.raises(ValueError):
        train("invalid", "pass")
    with pytest.raises(ValueError):
        train("jarvis/L4/24", "pass", profile="../invalid")

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "call", interrupted)
    with pytest.raises(KeyboardInterrupt):
        train("jarvis/L4/24", "pass")
    assert not list(training_times.directory(tmp_path).iterdir())


def labelled_run(root, name, offer, seconds, *, correct, calibration="same"):
    match = "2026cur_qm8"
    save_job(root, name, offer, seconds, id=name, replay=name)
    run = root / ".parallax-dev/runs" / name
    run.mkdir(parents=True)
    settings = {
        "tracking_backend": "sam3",
        "window_labels": True,
        "judge_phase_exclusive": correct,
    }
    (run / "input.json").write_text(
        json.dumps({"match": match, "fingerprint": "same", "settings": settings})
    )
    report = {
        "match_key": match,
        "job_id": name,
        "status": "done",
        "replay": {
            "match_key": match,
            "status": "complete",
            "red_teams": ["1"],
            "blue_teams": ["2"],
        },
    }
    (run / "job.json").write_text(json.dumps(report))
    labels = root / "data/eval/ground_truth" / match
    labels.mkdir(parents=True, exist_ok=True)
    frames = list(range(0, 61, 15))
    gt = {
        "match_key": match,
        "team": "1",
        "alliance": "red",
        "station": 1,
        "video": {"fps": 60, "fingerprint": "same"},
        "keyframes": [
            {"frame": n, "state": "visible", "field_xy": [1, 1]} for n in frames
        ],
    }
    (labels / "1.json").write_text(json.dumps(gt))
    path = root / "web/replays" / name / "meta.json"
    path.parent.mkdir(parents=True)
    meta = {
        "summary": {
            "tracking_backend_used": "sam3",
            "timings": {"sam3_tracking": 10},
            "calibration_version": calibration,
            "window_labels": {"request_errors": 0},
            "fps": 4,
        },
        "frames": [
            {
                "frame_num": n,
                "robots": [
                    {
                        "slot": "R1",
                        "team_number": "1" if correct else "2",
                        "field_pos": [1, 1],
                    }
                ],
            }
            for n in frames
        ],
    }
    path.write_text(json.dumps(meta))
    return path


def test_accuracy_policies_and_cache(inventory, linked, monkeypatch):
    source, root = linked
    monkeypatch.setattr(gpu, "ROOT", root)
    monkeypatch.setattr(gpu.gpu_accuracy, "ROOT", source)
    jarvis, cloud = inventory
    labelled_run(source, "cheap", jarvis[0], 600, correct=False)
    path = labelled_run(source, "accurate", cloud[0], 900, correct=True)
    dev_plan = plan("inference")
    assert dev_plan["recommendation"]["gpu"] == "L4"
    assert dev_plan["recommendation"]["accuracy"]["label_wrong"] == 1
    assert "provisional" in dev_plan["accuracy_warning"]
    cache = source / ".parallax-dev/accuracy/accurate.json"
    assert set(json.loads(cache.read_text())) == {"signature", "cohort", "score"}
    monkeypatch.setattr(gpu.gpu_accuracy, "ROOT", root)
    labels = root / "data/eval/ground_truth/2026cur_qm8/1.json"
    labels.parent.mkdir(parents=True)
    labels.write_bytes((source / labels.relative_to(root)).read_bytes())
    with monkeypatch.context() as m:
        m.setattr(
            gpu.gpu_accuracy, "measure", lambda *a: pytest.fail("Expected cached score")
        )
        production = plan("evaluation", "--mode", "production")
        assert production["basis"] == "accuracy"
        best = production["recommendation"]
        assert best["gpu"] == "A6000" and best["accuracy"]["label_correct"] == 1
        assert best["accuracy"]["runs"] == 1 and best["accuracy"]["processed"] == 5
        assert plan("inference", "--max-wrong", "0.1")["recommendation"] == best
        assert plan("inference", "--goal", "speed")["recommendation"]["gpu"] == "L4"
    meta = json.loads(path.read_text())
    meta["summary"]["window_labels"]["request_errors"] = 1
    path.write_text(json.dumps(meta))
    assert not plan("evaluation", "--mode", "production", "--min-correct", "0.5")[
        "recommendation"
    ]
    labels.write_text("{}")
    assert not plan("inference", "--mode", "production")["recommendation"]
    assert plan("inference")["recommendation"]["gpu"] == "L4"


def test_incompatible_accuracy_and_limits(inventory, tmp_path, monkeypatch):
    monkeypatch.setattr(gpu.gpu_accuracy, "ROOT", tmp_path)
    assert not plan("inference", "--mode", "production")["recommendation"]
    assert not plan("inference", "--min-correct", "0")["recommendation"]
    labelled_run(tmp_path, "one", inventory[0][0], 300, correct=True)
    labelled_run(
        tmp_path, "two", inventory[1][0], 100, correct=True, calibration="different"
    )
    assert not plan("inference", "--mode", "production")["recommendation"]
    assert plan("inference", "--mode", "production", "--provider", "lambda")[
        "recommendation"
    ]
    with pytest.raises(ValueError):
        plan("training", "--mode", "production")
    with pytest.raises(ValueError):
        plan("inference", "--max-wrong", "nan")


@pytest.mark.parametrize(
    "failure",
    [
        {"failed_at": "Tracking robots and analyzing commentary"},
        {"cleanup_failed": True},
        {"deadline": 3700},
        {"minutes": 60},
        {"key_pending": True},
    ],
)
def test_recovered_replay_only_contributes_accuracy(
    inventory, tmp_path, monkeypatch, failure
):
    monkeypatch.setattr(gpu.gpu_accuracy, "ROOT", tmp_path)
    offer = inventory[0][0]
    labelled_run(tmp_path, "recovered", offer, 44536, correct=True)
    path = tmp_path / ".parallax-dev/cloud/recovered/job.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | failure))
    save_job(tmp_path, "normal", offer, 600, deadline=700)
    row = plan("evaluation", "--provider", "jarvis")["recommendation"]
    assert row["history_samples"] == 1 and row["seconds"] == 600
    assert row["accuracy"]["runs"] == 1 and row["accuracy"]["label_correct"] == 1


@pytest.mark.parametrize("slug", ["vast", "runpod"])
def test_marketplace_comparison(monkeypatch, inventory, slug):
    name = gpu.NAMES[slug]
    offer = inventory[0][0] | {"provider": name}
    monkeypatch.setattr(gpu.PROVIDERS[name], "rates", lambda: [offer])
    assert plan("inference", "--provider", slug)["recommendation"]["provider"] == name
