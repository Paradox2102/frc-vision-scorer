"""showcase.app over a temp local storage: caching headers, gzip, Range, 405,
traversal, SPA fallback, S3 redirect."""
from __future__ import annotations

import gzip
import json

import pytest
from fastapi.testclient import TestClient

from showcase import config
from showcase.app import create_app
from showcase.storage import LocalStorage

BIG = {"schema": "parallax.showcase.index", "version": 1,
       "events": [{"event_key": f"2026e{i}", "name": "x" * 40} for i in range(40)]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    for k in ("AWS_S3_BUCKET_NAME", "S3_BUCKET"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SHOWCASE_DATA_DIR", str(tmp_path / "data"))
    st = LocalStorage(tmp_path / "data")
    st.put_bytes("site/index.json", json.dumps(BIG).encode())
    st.put_bytes("site/field/2026.jpg", b"\xff\xd8jpeg")
    st.put_bytes("media/2026cur/2026cur_qm8/hud.mp4", bytes(range(256)) * 40)
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html><title>Parallax SPA</title>")
    (static / "app.js").write_text("console.log(1)")
    (static / "favicon.ico").write_bytes(b"ico")
    (tmp_path / "secret.txt").write_text("nope")
    return config.load(), st, static


@pytest.fixture
def client(env):
    settings, st, static = env
    return TestClient(create_app(settings, st, static))


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_data_etag_304_and_cache_headers(client):
    r = client.get("/data/index.json", headers={"Accept-Encoding": "identity"})
    assert r.status_code == 200 and r.json() == BIG
    assert r.headers["cache-control"] == "public, max-age=60"
    etag = r.headers["etag"]
    assert etag.startswith('"') and not etag.startswith("W/")
    r2 = client.get("/data/index.json", headers={"If-None-Match": etag})
    assert r2.status_code == 304 and r2.content == b"" and r2.headers["etag"] == etag
    assert client.get("/data/index.json", headers={"If-None-Match": '"other"'}).status_code == 200


def test_data_gzip(client):
    r = client.get("/data/index.json", headers={"Accept-Encoding": "gzip"})
    assert r.headers["content-encoding"] == "gzip"
    assert r.json() == BIG                                   # httpx decodes
    raw = client.get("/data/index.json", headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in raw.headers
    assert len(gzip.compress(raw.content)) < len(raw.content)


def test_data_image_and_missing(client):
    r = client.get("/data/field/2026.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert "content-encoding" not in r.headers
    m = client.get("/data/events/nope/event.json")
    assert m.status_code == 404 and m.json()["error"]
    assert client.get("/data/index.txt").status_code == 404          # extension not served


def test_data_cache_ttl(env):
    settings, st, static = env
    c = TestClient(create_app(settings, st, static))
    assert c.get("/data/index.json").status_code == 200
    st.put_bytes("site/index.json", b'{"changed":true}')
    assert c.get("/data/index.json").json() == BIG                   # served from cache
    c.app.state.data_cache.clear()
    assert c.get("/data/index.json").json() == {"changed": True}


def test_media_range(client):
    full = bytes(range(256)) * 40
    r = client.get("/media/2026cur/2026cur_qm8/hud.mp4")
    assert r.status_code == 200 and r.content == full
    assert r.headers["accept-ranges"] == "bytes" and r.headers["content-type"] == "video/mp4"
    p = client.get("/media/2026cur/2026cur_qm8/hud.mp4", headers={"Range": "bytes=100-199"})
    assert p.status_code == 206 and p.content == full[100:200]
    assert p.headers["content-range"] == f"bytes 100-199/{len(full)}"
    assert client.get("/media/2026cur/2026cur_qm8/none.mp4").status_code == 404
    assert client.get("/media/2026cur/x.json").status_code == 404


@pytest.mark.parametrize("method", ["post", "put", "delete", "patch"])
def test_non_get_is_405(client, method):
    r = getattr(client, method)("/data/index.json")
    assert r.status_code == 405 and "GET" in r.headers["allow"]
    assert getattr(client, method)("/").status_code == 405


def test_head_allowed(client):
    assert client.head("/data/index.json").status_code == 200
    assert client.head("/healthz").status_code == 200


@pytest.mark.parametrize("path", ["/data/..%2Fsecret.txt", "/data/%2e%2e/%2e%2e/secret.json",
                                  "/data/../../secret.json", "/media/..%2F..%2Fsecret.mp4",
                                  "/data/%2Fetc%2Fpasswd.json", "/static/..%2F..%2Fsecret.txt"])
def test_traversal_rejected(client, path):
    r = client.get(path)
    assert b"nope" not in r.content
    assert r.status_code in (404, 400) or b"Parallax SPA" in r.content


def test_spa_fallback_and_static(client):
    for path in ("/", "/how-it-works", "/events", "/events/2026cur",
                 "/events/2026cur/matches/2026cur_qm8", "/events/2026cur/teams/254"):
        r = client.get(path)
        assert r.status_code == 200 and b"Parallax SPA" in r.content, path
        assert r.headers["cache-control"] == "no-cache"
    s = client.get("/static/app.js")
    assert s.status_code == 200 and s.text == "console.log(1)"
    assert s.headers["cache-control"] == "no-cache"
    assert client.get("/favicon.ico").content == b"ico"
    assert client.get("/static/missing.js").status_code == 404
    # file-looking paths that do not exist are 404s, not the app shell
    for path in ("/wp-login.php", "/events/2026cur/.env", "/robots.txt"):
        assert client.get(path).status_code == 404, path


def test_placeholder_without_index(env, tmp_path):
    settings, st, _ = env
    c = TestClient(create_app(settings, st, tmp_path / "no_static"))
    r = c.get("/events")
    assert r.status_code == 200 and b"Parallax" in r.content


def test_security_headers(client):
    r = client.get("/")
    h = r.headers
    assert h["x-content-type-options"] == "nosniff"
    assert h["referrer-policy"]
    csp = h["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "frame-src https://www.youtube-nocookie.com" in csp
    assert "https://i.ytimg.com" in csp


class _FakeS3Storage:
    backend = "s3"

    def __init__(self):
        self.signed = 0
        self.objects = {"media/e/m/hud.mp4": b"x", "site/index.json": b"{}"}

    def get_bytes(self, key):
        return self.objects.get(key)

    def exists(self, key):
        return key in self.objects

    def presigned_get(self, key, ttl_s):
        self.signed += 1
        return f"https://bkt.t3.storage.dev/{key}?sig={self.signed}"


def test_s3_media_redirects_and_reuses_signature(monkeypatch, tmp_path):
    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "bkt")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://t3.storage.dev")
    st = _FakeS3Storage()
    c = TestClient(create_app(config.load(), st, tmp_path), follow_redirects=False)
    r1 = c.get("/media/e/m/hud.mp4")
    assert r1.status_code == 302 and r1.headers["location"].endswith("?sig=1")
    r2 = c.get("/media/e/m/hud.mp4")
    assert r2.headers["location"] == r1.headers["location"] and st.signed == 1
    assert c.get("/media/e/m/other.mp4").status_code == 404
    assert "https://bkt.t3.storage.dev" in r1.headers["content-security-policy"]
    assert c.get("/data/index.json").json() == {}


def test_media_ignores_query_and_caches_versioned_forever(client):
    full = bytes(range(256)) * 40
    v = client.get("/media/2026cur/2026cur_qm8/hud.mp4?v=0123456789")
    assert v.status_code == 200 and v.content == full
    assert v.headers["cache-control"] == "public, max-age=31536000, immutable"
    r = client.get("/media/2026cur/2026cur_qm8/hud.mp4?v=0123456789",
                   headers={"Range": "bytes=10-19"})
    assert r.status_code == 206 and r.content == full[10:20]
    bare = client.get("/media/2026cur/2026cur_qm8/hud.mp4")
    assert bare.headers["cache-control"] == "public, max-age=300"
    assert client.get("/media/2026cur/2026cur_qm8/none.mp4?v=1").status_code == 404


def test_s3_media_redirect_ignores_version(monkeypatch, tmp_path):
    monkeypatch.setenv("AWS_S3_BUCKET_NAME", "bkt")
    st = _FakeS3Storage()
    c = TestClient(create_app(config.load(), st, tmp_path), follow_redirects=False)
    r = c.get("/media/e/m/hud.mp4?v=0123456789")
    assert r.status_code == 302 and "media/e/m/hud.mp4" in r.headers["location"]
    assert "v=0123456789" not in r.headers["location"]
