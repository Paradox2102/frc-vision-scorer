"""The layered page of a one-pass replay, served by the app."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "web"))


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from web import app

    folder = tmp_path / "abc"
    folder.mkdir()
    video = tmp_path / "match.mp4"
    video.write_bytes(bytes(range(200)))
    rows = {"abc": {"id": "abc", "label": "Q14 <script>", "match_key": "2026casnd_qm14", "meta_path": str(folder / "meta.json"), "source_video_path": str(video), "duration_sec": 170.0}}

    async def get_replay(rid):
        return rows.get(rid)

    monkeypatch.setattr(app.database, "get_replay", get_replay)
    return TestClient(app.app), folder


def test_only_one_pass_replays_have_layers(client):
    http, folder = client
    assert http.get("/layers/abc/").status_code == 404
    assert http.get("/layers/nobody/").status_code == 404
    for name in ("whole_match.json", "floor_fuel.json.gz"):
        (folder / name).write_text("{}")
    page = http.get("/layers/abc/")
    assert page.status_code == 200 and "<h1>Q14 &lt;script&gt;</h1>" in page.text and "{{layers}}" not in page.text
    assert http.get("/layers/abc/matches.json").json()[0]["slug"] == "match"
    assert http.get("/layers/abc/meta.json").status_code == 404  # nothing but the page's own files


def test_the_recording_can_be_skipped_through(client):
    http, folder = client
    for name in ("whole_match.json", "floor_fuel.json.gz"):
        (folder / name).write_text("{}")
    part = http.get("/layers/abc/video.mp4", headers={"Range": "bytes=10-19"})
    assert part.status_code == 206 and part.content == bytes(range(10, 20))


def test_the_field_drawing_is_never_seen_half_written(tmp_path, monkeypatch):
    from web.field.onepass import layers

    layers.plan("2026cur", tmp_path)
    whole, write, seen = (tmp_path / "field.jpg").read_bytes(), layers.cv2.imwrite, []

    def slow(path, *rest):
        Path(path).write_bytes(whole[:100])
        seen.append((tmp_path / "field.jpg").read_bytes())  # somebody else asks for it right now
        return write(path, *rest)

    monkeypatch.setattr(layers.cv2, "imwrite", slow)
    layers.plan("2026cur", tmp_path)
    assert seen == [whole] and (tmp_path / "field.jpg").read_bytes() == whole
    assert [p.name for p in tmp_path.iterdir()] == ["field.jpg"]
