"""Serve a replay even when its optional thumbnail was never imported."""

import sqlite3

from tests.test_cloud_app import database
from tests.test_cloud_app import offline as isolated_scorer  # noqa: F401


def test_replay_thumbnail(isolated_scorer, tmp_path):  # noqa: F811
    assert database.DB_PATH.parent == tmp_path
    thumb = tmp_path / "thumb.jpg"
    thumb.write_bytes(b"\xff\xd8\xff\xd9")
    with isolated_scorer.client() as client:
        with sqlite3.connect(database.DB_PATH) as db:
            db.executemany(
                "INSERT INTO replays(id,thumb_path,status) VALUES(?,?,'complete')",
                [
                    ("null", None),
                    ("empty", ""),
                    ("directory", str(tmp_path)),
                    ("missing", str(tmp_path / "missing.jpg")),
                    ("ok", str(thumb)),
                ],
            )
        for key in ("absent", "null", "empty", "directory", "missing"):
            result = client.get(f"/api/replays/{key}/thumb")
            assert result.status_code == 404
            assert result.json() == {"error": "not found"}
        result = client.get("/api/replays/ok/thumb")
        assert result.status_code == 200
        assert result.headers["content-type"] == "image/jpeg"
        assert result.content == thumb.read_bytes()
