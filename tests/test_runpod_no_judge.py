"""team1241: `rp up --no-judge` runs a pod without the local FRC Judge adapter."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

RUNPOD = Path(__file__).resolve().parents[1] / "deploy" / "runpod"
sys.path.insert(0, str(RUNPOD))
_spec = importlib.util.spec_from_file_location("runpod_cli", RUNPOD / "runpod_cli.py")
cli = importlib.util.module_from_spec(_spec)
sys.modules["runpod_cli"] = cli
_spec.loader.exec_module(cli)

JUDGE = [w for w in cli.WEIGHTS if w.judge]


def _fake_checkout(tmp_path: Path, *, with_judge: bool) -> Path:
    for w in cli.WEIGHTS:
        if not w.required or (w.judge and not with_judge):
            continue
        p = tmp_path / w.rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\0" * 8192)
    return tmp_path


def test_only_the_judge_adapter_is_marked():
    assert [w.rel for w in JUDGE] == ["data/teacher/models/frc_judge_e4b_v3.tar"]


def test_manifest_without_adapter_fails_by_default(tmp_path):
    main = _fake_checkout(tmp_path, with_judge=False)
    with pytest.raises(SystemExit, match="frc_judge_e4b_v3.tar"):
        cli.weights_manifest(main, include_optional=False)


def test_manifest_skips_adapter_with_no_judge(tmp_path):
    main = _fake_checkout(tmp_path, with_judge=False)
    (main / "yolo26n.pt").write_bytes(b"\0" * 8192)
    fallback = main / "checkpoints/sam2.1_hiera_small.pt"
    fallback.parent.mkdir()
    fallback.write_bytes(b"\0" * 8192)
    rows = cli.weights_manifest(main, include_optional=False, include_judge=False)
    names = {rel for _, rel, _ in rows}
    assert "data/teacher/models/frc_judge_e4b_v3.tar" not in names
    assert "checkpoints/sam2.1_hiera_small.pt" not in names
    assert "yolo26n.pt" in names


def test_manifest_allows_uncached_person_detector_but_rejects_pointers(tmp_path):
    main = _fake_checkout(tmp_path, with_judge=True)
    assert "yolo26n.pt" not in {rel for _, rel, _ in cli.weights_manifest(main)}
    (main / "yolo26n.pt").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(SystemExit, match="git-LFS pointer"):
        cli.weights_manifest(main)


def test_manifest_ships_adapter_when_judge_is_on(tmp_path):
    main = _fake_checkout(tmp_path, with_judge=True)
    names = {rel for _, rel, _ in cli.weights_manifest(main, include_optional=False)}
    assert "data/teacher/models/frc_judge_e4b_v3.tar" in names


@pytest.mark.parametrize("state,flag", [({}, ""), ({"no_judge": False}, ""),
                                        ({"no_judge": True}, "--no-judge"),
                                        ({"no_vllm": True}, "--no-vllm"),
                                        ({"no_judge": True, "no_vllm": True}, "--no-judge --no-vllm")])
def test_bootstrap_flags_follow_pod_state(state, flag):
    assert cli.pod_boot_args(state) == flag


def test_up_accepts_no_judge():
    ap = cli.build_parser()
    assert ap.parse_args(["up", "--no-judge"]).no_judge is True
    assert ap.parse_args(["up"]).no_judge is False
    assert ap.parse_args(["up", "--no-vllm"]).no_vllm is True


def test_detector_manifest_uses_preferred_checkpoints_with_per_view_fallback(tmp_path):
    root = _fake_checkout(tmp_path, with_judge=False)
    models = [item for item in cli.WEIGHTS if item.fallback]
    assert len(models) == 2
    extras = {
        "data/teacher/models/field_keypoints_2026.pt",
        "models/fuel_yolo26s.pt",
        "models/fuel_launch_net.pt",
    }

    def names():
        return {
            rel for _, rel, _ in cli.weights_manifest(
                root, include_optional=False, include_judge=False
            )
        }

    # A fresh source-only checkout still supports the split models.
    assert not names().intersection(extras)
    for rel in extras.union({m.rel for m in models}, {m.fallback for m in models}):
        p = root / rel
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(b"0" * 8192)
    assert extras | {m.rel for m in models} <= names()
    assert not names().intersection({m.fallback for m in models})
    (root / models[1].rel).unlink()
    assert {models[0].rel, models[1].fallback} <= names()
    (root / models[0].rel).write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(SystemExit, match="git-LFS pointer"):
        names()
