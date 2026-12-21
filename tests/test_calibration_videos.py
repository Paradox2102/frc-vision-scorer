"""/calibrate video picker: listing local videos, uploading one, and the
``video_path`` whitelist every frame-grabbing calibration route goes through.

Everything is redirected into tmp_path (footage dirs, upload dir, repo root, the
version store); the replays-table labels are monkeypatched — no real footage, DB,
network or GPU.
"""
import importlib
import os

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from web.field import auto_calibrate as ac
from web.field import store as field_store

HEX = "0123456789abcdef0123456789abcdef"


@pytest.fixture
def env(tmp_path, monkeypatch):
    mod = importlib.import_module("web.app")
    root = tmp_path / "repo"
    footage, videos, uploads = (root / "data" / "test_footage", root / "data" / "videos",
                                root / "web" / "uploads")
    for d in (footage, videos, uploads):
        d.mkdir(parents=True)
    monkeypatch.setattr(mod, "PROJECT_ROOT", root)
    monkeypatch.setattr(mod, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(ac, "FOOTAGE_DIRS", (footage, videos))
    monkeypatch.setattr(ac, "DOWNLOAD_DIR", footage)
    monkeypatch.setattr(field_store, "UPLOAD_DIR", tmp_path / "store")
    monkeypatch.setattr(mod, "_calib_median_cache", {})
    monkeypatch.setattr(mod, "_match_stream_url",
                        lambda mk: pytest.fail("must not resolve a stream"))

    async def _rows():
        return []
    monkeypatch.setattr(mod.database, "replay_source_videos", _rows)
    return {"mod": mod, "root": root, "footage": footage, "videos": videos,
            "uploads": uploads, "tmp": tmp_path, "client": TestClient(mod.app)}


def _video(path, n=6, value=None, size=(64, 36), fourcc="mp4v"):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 1, size)
    assert w.isOpened(), f"no {fourcc} writer"
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), value if value is not None else 30 * i,
                        np.uint8))
    w.release()
    return path


def _touch(path, data=b"x" * 64, mtime=None):
    path.write_bytes(data)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


# ------------------------------------------------------------------ listing

def test_list_orders_event_first_and_labels(env, monkeypatch):
    f, v, u = env["footage"], env["videos"], env["uploads"]
    _touch(f / "evt_qm10.mp4", mtime=1000)
    _touch(f / "evt_qm2.mp4", mtime=1001)
    _touch(v / "evt_qm2.mp4", mtime=1002)          # shadowed by test_footage's copy
    _touch(f / "other_qm1.mp4", mtime=3000)
    _touch(f / "sim render.webm", mtime=4000)
    _touch(v / "old.mkv", mtime=500)
    _touch(f / "notes.txt")                         # not a video
    _touch(f / ".evt_qm3.mp4.ab12cd34.part")        # an upload in flight
    _touch(f / "empty_qm9.mp4", data=b"")           # empty
    _touch(u / f"video_{HEX}.mp4", mtime=2000)
    _touch(u / "video_short.mp4")                   # not a content-addressed upload
    _touch(u / "calibration_evt_main.json")

    async def _rows():
        return [{"source_video_path": f"/elsewhere/web/uploads/video_{HEX}.mp4",
                 "match_key": "evt_qm1", "label": "Qual 1 rerun"},
                {"source_video_path": "/x/video_ffff.mp4", "match_key": "evt_qm5"}]
    monkeypatch.setattr(env["mod"].database, "replay_source_videos", _rows)

    r = env["client"].get("/api/calibration/videos", params={"event": "evt"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["upload_dir"] == "data/test_footage"
    paths = [x["path"] for x in j["videos"]]
    assert paths == [
        f"web/uploads/video_{HEX}.mp4",            # evt_qm1 (labelled from replays)
        "data/test_footage/evt_qm2.mp4",           # qm2: the one the match reads first
        "data/videos/evt_qm2.mp4",
        "data/test_footage/evt_qm10.mp4",
        "data/test_footage/sim render.webm",       # then the rest, newest first
        "data/test_footage/other_qm1.mp4",
        "data/videos/old.mkv",
    ]
    by = {x["path"]: x for x in j["videos"]}
    up = by[f"web/uploads/video_{HEX}.mp4"]
    assert up["source"] == "upload" and up["match_key"] == "evt_qm1"
    assert up["event_match"] and up["label"] == "Qual 1 rerun" and not up["match_default"]
    assert by["data/test_footage/evt_qm2.mp4"]["match_default"] is True
    assert by["data/videos/evt_qm2.mp4"]["match_default"] is False
    assert by["data/test_footage/other_qm1.mp4"]["match_key"] == "other_qm1"
    assert by["data/test_footage/other_qm1.mp4"]["event_match"] is False
    assert by["data/test_footage/sim render.webm"]["match_key"] is None
    assert by["data/test_footage/evt_qm10.mp4"]["size"] == 64


def test_list_survives_db_errors_and_no_event(env, monkeypatch):
    _touch(env["footage"] / "evt_qm1.mp4")

    async def _boom():
        raise RuntimeError("no replays table")
    monkeypatch.setattr(env["mod"].database, "replay_source_videos", _boom)
    r = env["client"].get("/api/calibration/videos")
    assert r.status_code == 200
    (only,) = r.json()["videos"]
    assert only["event_match"] is False and only["match_default"] is True


# --------------------------------------------------------- video_path whitelist

def test_resolve_allows_footage_dirs_and_uploads(env):
    mod, root = env["mod"], env["root"]
    (env["footage"] / "sub").mkdir()
    for p in (_touch(env["footage"] / "a.mp4"), _touch(env["videos"] / "b.webm"),
              _touch(env["footage"] / "sub" / "c.mkv"),
              _touch(env["uploads"] / f"video_{HEX}.webm")):
        rel = p.relative_to(root).as_posix()
        assert mod._resolve_calib_video_path(rel) == (p.resolve(), None)
        assert mod._resolve_calib_video_path(str(p)) == (p.resolve(), None)


@pytest.mark.parametrize("raw", [
    "data/test_footage/../secret.mp4",
    "data/test_footage/../../etc/passwd.mp4",
    "/etc/passwd",
    "data/secret.mp4",
    "web/uploads/calibration_evt_main.mp4",          # uploads: only video_<md5>.*
    f"web/uploads/sub/video_{HEX}.mp4",
    "https://example.com/data/test_footage/x.mp4",
    "file:///etc/passwd",
])
def test_resolve_rejects_escapes(env, raw):
    (env["root"] / "data" / "secret.mp4").write_bytes(b"x")
    path, err = env["mod"]._resolve_calib_video_path(raw)
    assert path is None and err == "video_path outside allowed directory"


def test_resolve_rejects_symlink_out_of_footage_and_bad_suffix(env):
    mod = env["mod"]
    outside = _touch(env["tmp"] / "outside.mp4")
    (env["footage"] / "link.mp4").symlink_to(outside)
    assert mod._resolve_calib_video_path("data/test_footage/link.mp4")[1] == \
        "video_path outside allowed directory"
    _touch(env["footage"] / "notes.txt")
    assert mod._resolve_calib_video_path("data/test_footage/notes.txt") == \
        (None, "unsupported video extension")
    for bad in ("", None, 5, "a\x00b.mp4"):
        assert mod._resolve_calib_video_path(bad)[0] is None


def test_resolve_follows_symlinked_footage_dir(env, monkeypatch):
    """A worktree's data/test_footage is a symlink into the main checkout: both sides
    of the containment check must be resolved."""
    real = env["tmp"] / "main_checkout_footage"
    real.mkdir()
    p = _touch(real / "evt_qm1.mp4")
    link = env["root"] / "data" / "linked_footage"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(ac, "FOOTAGE_DIRS", (link,))
    assert env["mod"]._resolve_calib_video_path("data/linked_footage/evt_qm1.mp4") == \
        (p.resolve(), None)


# ------------------------------------------------------- frame grabs by video_path

def test_panel_correction_is_stable_across_calibration_and_cached_medians(env):
    from web.field.composite_layout import save_event_layout
    family = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    save_event_layout("2026test", {"cameras": {
        "main": {"crop": [0, 0, 240, 120]},
        "corner_left": {"crop": [0, 120, 240, 120]},
    }})
    path = env["videos"] / "2026test_qm1.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 1, (240, 240))
    assert writer.isOpened()
    frame = np.full((240, 240, 3), 255, np.uint8)
    frame[20:100, 140:220] = cv2.aruco.generateImageMarker(family, 8, 80)[:, ::-1, None]
    frame[140:220, 140:220] = cv2.aruco.generateImageMarker(family, 27, 80)[:, :, None]
    for _ in range(8):
        writer.write(frame)
    writer.release()
    for camera, status, tag in (("main", "mirrored", "8"), ("corner_left", "normal", "27"),
                                ("main", "mirrored", "8")):
        response = env["client"].post("/api/calibration/frame", json={
            "event": "2026test", "match_key": path.stem, "camera": camera,
            "timestamp": 3, "aggregate": True})
        assert response.status_code == 200
        data = response.json()
        assert data["aggregated"] and data["orientation"]["status"] == status
        x = np.mean(np.array(data["detected_tags"][tag])[:, 0])
        assert x == pytest.approx(60 if camera == "main" else 180, abs=2)


def test_frame_route_reads_picked_video_over_match(env):
    _video(env["footage"] / "evt_qm2.mp4", value=10)        # the match's footage
    _video(env["videos"] / "picked.mp4", value=200)
    c = env["client"]
    r = c.post("/api/calibration/frame", json={
        "timestamp": 2, "camera": "main", "event": "evt",
        "match_key": "evt_qm2", "video_path": "data/videos/picked.mp4"})
    assert r.status_code == 200, r.text
    img = cv2.imdecode(np.frombuffer(__import__("base64").b64decode(r.json()["frame"]),
                                     np.uint8), cv2.IMREAD_COLOR)
    assert img.mean() > 150                                  # the picked video's frame
    r2 = c.post("/api/calibration/frame", json={
        "timestamp": 2, "camera": "main", "event": "evt",
        "video_path": "data/test_footage/../../outside.mp4"})
    assert r2.status_code == 400 and "outside allowed" in r2.json()["error"]
    r3 = c.post("/api/calibration/frame", json={
        "timestamp": 2, "camera": "main", "video_path": "data/videos/missing.mp4"})
    assert r3.status_code == 400 and r3.json()["error"] == "video not found"


def test_aggregate_and_refine_tag_accept_video_path(env):
    _video(env["footage"] / "picked.mp4", n=12, value=90)
    mod = env["mod"]
    info = {}
    frame, err = mod._read_composite_frame(
        {"video_path": "data/test_footage/picked.mp4", "timestamp": 5, "aggregate": True},
        info)
    assert err is None and info["aggregated"] is True and frame.shape[:2] == (36, 64)
    r = env["client"].post("/api/calibration/refine-tag", json={
        "camera": "main", "timestamp": 5, "video_path": "data/test_footage/picked.mp4",
        "u": 10, "v": 10, "id": 3})
    assert r.status_code == 200 and r.json() == {"corners": None}


def test_webm_video_path_reads_frames(env):
    p = env["footage"] / "sim.webm"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"VP80"), 2, (64, 36))
    if not w.isOpened():
        pytest.skip("OpenCV build has no VP8 writer")
    for i in range(8):
        w.write(np.full((36, 64, 3), 25 * i, np.uint8))
    w.release()
    frame, err = env["mod"]._read_composite_frame(
        {"video_path": "data/test_footage/sim.webm", "timestamp": 2})
    assert err is None
    assert abs(int(frame.mean()) - 100) <= 8                 # frame 4 = 2 s at 2 fps


def test_solve_tags_stores_video_path_in_source(env):
    from web.field.field_model import FieldModel
    from tests._field_synth import truth_pinhole_camera, project_tag_corners
    fm = FieldModel.load("2026-rebuilt-welded")
    cam = truth_pinhole_camera(D=np.array([-0.12, 0.02, 0.0, 0.0, 0.0]))
    corr = project_tag_corners(cam, fm)
    auto = {str(tid): corr[tid][0].tolist() for tid in corr}
    r = env["client"].post("/api/calibration/solve-tags", json={
        "event": "evt_vid", "camera": "main", "season": "2026-rebuilt-welded",
        "image_size": list(cam.image_size), "auto_tags": auto, "manual_tags": [],
        "start_match": "evt_vid_qm4", "timestamp": 12, "match_key": None,
        "video_path": "data/test_footage/sim.webm"})
    assert r.status_code == 200, r.text
    (v,) = field_store.load_versions("evt_vid", "main")
    assert v["start_match"] == "evt_vid_qm4"                # anchor stays the match
    assert v["source"]["video_path"] == "data/test_footage/sim.webm"
    assert v["source"]["match_key"] is None


# ------------------------------------------------------------------ upload

def _upload(client, name, data, headers=None, **form):
    return client.post("/api/calibration/videos/upload",
                       files={"file": (name, data, "video/mp4")}, data=form,
                       headers={"X-FRC-Calibrate": "1"} if headers is None else headers)


def test_upload_requires_csrf_header(env):
    src = _video(env["tmp"] / "src.mp4").read_bytes()
    r = _upload(env["client"], "nohdr.mp4", src, headers={})
    assert r.status_code == 403
    assert not any(p.name.startswith("nohdr") for p in env["tmp"].rglob("*"))


def test_upload_sanitises_name_and_refuses_overwrite(env):
    src = _video(env["tmp"] / "src.mp4").read_bytes()
    c = env["client"]
    r = _upload(c, "../../evil name!.MP4", src)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["path"] == "data/test_footage/evil_name.mp4" and j["name"] == "evil_name.mp4"
    assert (env["footage"] / "evil_name.mp4").read_bytes() == src
    assert j["match_key"] is None and j["size"] == len(src) and j["fps"] == 1.0
    r2 = _upload(c, "evil name!.mp4", src)
    assert r2.status_code == 409 and r2.json()["exists"] is True
    r3 = _upload(c, "evil name!.mp4", src, force="true")
    assert r3.status_code == 200
    assert sorted(p.name for p in env["footage"].iterdir()) == ["evil_name.mp4"]


def test_upload_as_match_footage(env):
    src = _video(env["tmp"] / "src.mp4").read_bytes()
    r = _upload(env["client"], "whatever.mp4", src, match_key="evt_qm7")
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["path"] == "data/test_footage/evt_qm7.mp4"
    assert j["match_key"] == "evt_qm7" and j["match_default"] is True
    assert ac.local_video_for("evt_qm7") == env["footage"] / "evt_qm7.mp4"


@pytest.mark.parametrize("name,form,err", [
    ("clip.txt", {}, "unsupported video extension"),
    ("clip", {}, "unsupported video extension"),
    ("clip.mp4", {"match_key": "../../x"}, "invalid match key"),
    ("clip.mp4", {"match_key": "evt_qm7/../../x"}, "invalid match key"),
])
def test_upload_rejects_bad_names(env, name, form, err):
    r = _upload(env["client"], name, b"\x00" * 100, **form)
    assert r.status_code == 400 and err in r.json()["error"]
    assert list(env["footage"].iterdir()) == []


def test_upload_rejects_undecodable_and_leaves_nothing(env):
    r = _upload(env["client"], "junk.mp4", b"not a video at all" * 100)
    assert r.status_code == 400 and "not a readable video" in r.json()["error"]
    assert list(env["footage"].iterdir()) == []              # no .part, no file


# ------------------------------------------------- prior-year per-event folders
# data/prior_years/<event>/<event>_<match>.mp4 holds the 2023 / 2024 broadcasts, so
# the manual AprilTag tool can calibrate those seasons from the event's own footage.

@pytest.fixture
def prior(env, monkeypatch):
    prior_dir = env["root"] / "data" / "prior_years"
    ev = prior_dir / "2024cur"
    ev.mkdir(parents=True)
    (prior_dir / "overlay_review").mkdir()
    monkeypatch.setattr(ac, "FOOTAGE_DIRS", (env["footage"], env["videos"], prior_dir))
    return {"dir": prior_dir, "event": ev}


def test_local_video_for_reads_per_event_folder(prior):
    _touch(prior["event"] / "2024cur_qm1.mp4")
    assert ac.local_video_for("2024cur_qm1") == prior["event"] / "2024cur_qm1.mp4"
    assert ac.local_video_for("2024cur_qm2") is None
    assert ac.local_video_for("2023cur_qm1") is None        # other event's folder


def test_flat_dirs_still_win_over_per_event_folder(env, prior):
    _touch(env["footage"] / "2024cur_qm1.mp4")
    _touch(prior["event"] / "2024cur_qm1.mp4")
    assert ac.local_video_for("2024cur_qm1") == env["footage"] / "2024cur_qm1.mp4"


def test_local_keys_for_event_include_per_event_folder_and_ignore_path_keys(prior):
    _touch(prior["event"] / "2024cur_qm1.mp4")
    _touch(prior["event"] / "2024cur_sf2m1.mp4")
    _touch(prior["event"] / "2024cur_qm1_option_A.mp4")     # a render, not match footage
    assert ac._local_keys_for_event("2024cur", ac.FOOTAGE_DIRS) == {"2024cur_qm1",
                                                                    "2024cur_sf2m1"}
    assert ac._local_keys_for_event("../2024cur", ac.FOOTAGE_DIRS) == set()
    assert ac._local_keys_for_event("", ac.FOOTAGE_DIRS) == set()


def test_picker_lists_event_footage_but_not_renders_or_parts(env, prior):
    _touch(prior["event"] / "2024cur_qm1.mp4")
    _touch(prior["event"] / "2024cur_qm6.f137.mp4.part")    # a download in flight
    _touch(prior["event"] / "crescendo_gt.json")
    _touch(prior["dir"] / "overlay_review" / "2024cur_qm1_option_A.mp4")
    j = env["client"].get("/api/calibration/videos", params={"event": "2024cur"}).json()
    paths = [e["path"] for e in j["videos"]]
    assert paths == ["data/prior_years/2024cur/2024cur_qm1.mp4"]
    assert j["videos"][0]["event_match"] and j["videos"][0]["match_default"]


def test_per_event_footage_is_a_readable_video_path(env, prior):
    _video(prior["event"] / "2024cur_qm1.mp4")
    path, err = env["mod"]._resolve_calib_video_path("data/prior_years/2024cur/2024cur_qm1.mp4")
    assert err is None and path.name == "2024cur_qm1.mp4"


# ------------------------------------------------------ tag-map marker groups

def test_tag_map_spreads_2024_clusters_and_leaves_2023_alone(env):
    c = env["client"]
    g24 = c.get("/api/calibration/tag-map", params={"event": "2024cur"}).json()["marker_groups"]
    # speaker pairs and stage triples sit < 1 m apart; amps / sources are far from each other
    assert g24 == [["3", "4"], ["7", "8"], ["11", "12", "13"], ["14", "15", "16"]]
    j23 = c.get("/api/calibration/tag-map", params={"event": "2023cur"}).json()
    assert j23["season_info"]["tag_family"] == "tag16h5" and len(j23["tags"]) == 8
    assert j23["marker_groups"] == []                       # grid tags are 1.7 m apart
    g25 = c.get("/api/calibration/tag-map", params={"event": "2025hop"}).json()["marker_groups"]
    assert ["17", "18", "19", "20", "21", "22"] in g25      # hand-picked list kept


def test_auto_marker_groups_links_chains_and_drops_singletons(env):
    f = env["mod"]._auto_marker_groups
    tags = {"1": {"x": 0, "y": 0}, "2": {"x": 0.9, "y": 0}, "3": {"x": 1.8, "y": 0},
            "4": {"x": 9, "y": 9}}
    assert f(tags) == [["1", "2", "3"]]
    assert f(tags, radius_m=0.5) == []
