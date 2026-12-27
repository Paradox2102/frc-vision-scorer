"""Offline offer selection. Provider methods other than rates are never needed."""

import argparse
import json
import subprocess

import pytest

from deploy.runpod import gpu_plan as gpu
from launcher.dev import add_commands


def plan(*args):
    parser = argparse.ArgumentParser()
    add_commands(parser)
    return gpu.plan(parser.parse_args(["gpu", *args]))


@pytest.fixture(autouse=True)
def inventory(monkeypatch):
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
    assert plan("evaluation", *measured)["basis"] == "rate"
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
            dict(job, stage="Failed"),
            dict(job, analysis_mode="batch"),
            dict(job, match="2026cur_qm9"),
            dict(job, config={"auto_period_only": True}),
        ]
    ):
        folder = tmp_path / ".parallax-dev/cloud" / str(index)
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps(sample))
    result = plan("inference", "--match", job["match"], "--goal", "speed")
    assert result["recommendation"]["seconds"] == 150
    with pytest.raises(ValueError):
        plan("training", "--match", job["match"])
