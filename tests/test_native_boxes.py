"""Run the real curation API against a disposable directory."""

import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVER = os.getenv("PARALLAX_TEST_HOST", ROOT / ".parallax-dev/blood/parallax")


@pytest.fixture
def boxes(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    for file in ("box_annotator.html", "negative_pruner.html"):
        shutil.copyfile(ROOT / "tools" / file, tools / file)
    (tools / "frame_X.png").write_bytes(b"png")
    root = tmp_path / "data/hard_negatives/boxes"
    root.mkdir(parents=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with (
        subprocess.Popen(
            [SERVER, "boxes", "--port", str(port)],
            cwd=tmp_path,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(tmp_path),
                "FRC_HOST": "127.0.0.1",
                "FRC_PORT": str(port),
            },
        ) as proc,
        httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as c,
    ):
        try:
            for _ in range(100):
                assert proc.poll() is None
                try:
                    response = c.get("/")
                    break
                except httpx.ConnectError:
                    time.sleep(0.03)
            else:
                pytest.fail("annotator did not start")
            assert response.content == (tools / "box_annotator.html").read_bytes()
            assert (
                c.get("/prune").content == (tools / "negative_pruner.html").read_bytes()
            )
            yield c, root
        finally:
            proc.terminate()
            proc.wait(timeout=6)


def test_prune_list_filters_and_normalizes_labels(boxes):
    c, root = boxes
    equipment = root / "equipment_2026hop_qm30" / "tablet2"
    legacy = root / "2026hop_qm30" / "hub3"
    equipment.mkdir(parents=True)
    legacy.mkdir(parents=True)
    (equipment / "frame00000100.jpg").write_bytes(b"equipment")
    (legacy / "frame00000200.jpg").write_bytes(b"legacy")
    result = c.get("/api/prune/images").json()
    assert result["count"] == 1
    assert result["images"][0]["label"] == "tablet"
    assert result["images"][0]["event"] == "2026hop_qm30"
    assert c.get("/api/prune/images?batch=all").json()["count"] == 2
    assert c.get("/api/prune/images?batch=legacy").json()["count"] == 1
    assert c.get("/api/prune/images?batch=invalid").status_code == 422


def test_prune_serves_and_deletes_crop(boxes):
    c, root = boxes
    rel = "equipment_event/radio/frame00000001.jpg"
    crop = root / rel
    crop.parent.mkdir(parents=True)
    crop.write_bytes(b"jpeg-data")
    args = {"params": {"path": rel}}
    assert c.get("/api/prune/image", **args).content == b"jpeg-data"
    assert (
        c.delete(
            "/api/prune/image", headers={"Origin": "https://example.org"}, **args
        ).status_code
        == 403
    )
    assert c.delete("/api/prune/image", **args).json() == {"deleted": rel}
    assert not crop.exists()


def test_prune_rejects_path_traversal(boxes):
    c, root = boxes
    outside = root.parent / "outside.jpg"
    outside.write_bytes(b"private")
    (root / "link.jpg").symlink_to(outside)
    for path in ("../outside.jpg", "%2e%2e/outside.jpg", "link.jpg", "_private.jpg"):
        for operation in (c.get, c.delete):
            assert (
                operation("/api/prune/image", params={"path": path}).status_code == 404
            )
    assert outside.read_bytes() == b"private"


def test_frame_and_box_roundtrip(boxes):
    c, root = boxes
    assert c.get("/api/frames").json() == ["frame_X.png"]
    assert c.get("/api/frame/frame_X.png").content == b"png"
    assert c.get("/api/boxes/frame_X.png").json() == []
    request = {"frame": "frame_X.png", "boxes": [{"x": 10, "y": 15}]}
    assert c.post("/api/save", json=request).json() == {
        "n": 1,
        "saved": str(root / "frame_X.json"),
    }
    assert c.get("/api/boxes/frame_X.png").json() == request["boxes"]
    assert c.post("/api/save", json={"frame": "../anything.png"}).status_code == 404
