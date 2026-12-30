"""Exercise capture → paired solves → blind review → score with no network or GPU."""

import gzip
import json

import cv2
import numpy as np
import pytest

from scripts import whole_match_batch as batch
from scripts import whole_match_review as review
from scripts.hindsight_panels import CORNER_SEARCH, COVERAGE_SEARCH
from web.field.calibration import CameraCalibration
from web.field.hindsight import capture

MATCH = "2026demo_qm1"
ROSTER = {str(i): "blue" if i < 4 else "red" for i in range(1, 7)}


def save(path, obj):
    path.write_text(json.dumps(obj))
    return str(path)


def example(tmp_path):
    video = tmp_path / "video.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120)
    )
    views = {
        "main": [0, 0, 160, 80],
        "corner_left": [0, 80, 80, 40],
        "corner_right": [80, 80, 80, 40],
    }
    epochs = {}
    for name, crop in views.items():
        cam = CameraCalibration.from_json(
            {
                "image_size": crop[2:],
                "crop_region": crop,
                "mode": "homography",
                "field_season": "2026-rebuilt-welded",
                "H": np.diag([0.1, 0.1, 1]).tolist(),
            }
        )
        epochs[name] = capture.sha(capture.encode(cam.to_json()))
        save(
            tmp_path / f"calibration_2026demo_{name}__v.json",
            {"calibration": cam.to_json()},
        )
    save(
        tmp_path / "composite_layout_2026demo.json",
        {
            "event_key": "2026demo",
            "cameras": {k: {"crop": v} for k, v in views.items()},
        },
    )
    frames, records = [], []
    for t in range(11):
        img = np.zeros((120, 160, 3), np.uint8)
        cv2.rectangle(img, (10 + t, 10), (45 + t, 50), (230, 90, 10), -1)
        writer.write(img)
        xy = [1 + t / 10, 1]
        rows = (
            [
                {
                    "slot": "B1",
                    "team_number": "1",
                    "confirmed": True,
                    "alliance": "blue",
                    "state": "visible",
                    "field_pos": xy,
                }
            ]
            if t >= 8
            else []
        )
        frames.append({"frame_num": t, "robots": rows})
        det = {"pos": xy, "color": "blue", "box": [10 + t, 10, 45 + t, 50]}
        records.append(
            {
                "kind": "update",
                "data": {
                    "frame": t,
                    "early": False,
                    "epochs": epochs,
                    "assigned": {"0": 0} if rows else {},
                    "dets": [det] if t != 4 else [],
                },
            }
        )
    writer.release()
    records.append({"kind": "delivered", "data": capture.compact_frames(frames)})
    summary = {
        "fps": 10,
        "periods": [
            {"label": "auto", "start_frame": 0, "end_frame": 3, "true_start_frame": 0},
            {"label": "teleop", "start_frame": 4, "end_frame": 10},
        ],
        "frame_count": 11,
        "processing_ranges": [[0, 10]],
        "output_center_push": {},
        "calibration_version": "v",
        "tracking_backend_used": "sam3",
        "timings": {"sam3_tracking": 1},
        "window_labels": {"windows": 1},
    }
    save(tmp_path / "meta.json", {"frames": frames, "summary": summary})
    save(
        tmp_path / "job.json",
        {
            "job_id": "j",
            "status": "done",
            "match_key": MATCH,
            "wall_final_s": 3,
            "replay": {"status": "complete", "match_key": MATCH},
        },
    )
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    blob = gzip.compress(b"\n".join(capture.encode(r) for r in records))
    (bundle / "00000.jsonl.gz").write_bytes(blob)
    sha = batch.h.file_hash(video)
    manifest = {
        "schema": capture.VERSION,
        "complete": True,
        "match": MATCH,
        "id": "j",
        "roster": ROSTER,
        "video_sha256": sha,
        "fingerprint": batch.gt.video_fingerprint(video),
        "config": {"tracking_backend": "sam3"},
        "fps": 10,
        "skip": 1,
        "summary": summary,
        "reader": {"s1": "ok"},
        "chunks": [
            {"name": "00000.jsonl.gz", "size": len(blob), "sha256": capture.sha(blob)}
        ],
    }
    save(bundle / "manifest.json", manifest)
    packet = {
        "version": 1,
        "video": sha,
        "step": 1,
        "frames": 11,
        "fps": 10,
        "views": views,
        "reads": [],
        "weights": ["b", "d"],
        "roster": {"red": ["4", "5", "6"], "blue": ["1", "2", "3"]},
    }
    entry = {
        "match": MATCH,
        "run": str(tmp_path),
        "video": str(video),
        "uploads": str(tmp_path),
        "split": "holdout",
        "extra": True,
    }
    # The confirmed tracker label alone is no longer identity evidence.
    native = [
        {
            "frame": t,
            "view": "main",
            "box": [8 + t, 8, 12 + t, 12],
            "confidence": 0.95,
            "color": "blue",
            "text": "1",
            "team": "1",
            "p": 0.99,
        }
        for t in (0, 1, 3, 6, 9, 10)
    ]
    entry["reads"] = save(tmp_path / "reads.json", dict(packet, reads=native))
    entry["corner_reads"] = save(
        tmp_path / "corner.json",
        dict(
            packet,
            version=2,
            corner_search=CORNER_SEARCH,
            views={k: v for k, v in views.items() if k != "main"},
        ),
    )
    entry["coverage_reads"] = save(
        tmp_path / "coverage.json",
        dict(
            packet,
            version=3,
            coverage_search=COVERAGE_SEARCH,
            sampled_frames=list(range(11)),
        ),
    )
    return entry


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.setattr(batch.h, "HOME", tmp_path)
    monkeypatch.setattr(batch, "MODELS", tmp_path)
    (tmp_path / "s4_embedder.pt").write_bytes(b"fixture")
    calls = []

    def extract(*args, **kwargs):
        calls.append(1)
        return {"keys": np.array([[0, 0]]), "vectors": np.ones((1, 2))}

    monkeypatch.setattr(batch.wm, "extract", extract)
    entry = example(tmp_path)
    args = [
        save(tmp_path / "plan.json", [entry]),
        "--out",
        str(tmp_path / "out"),
        "--blind",
        "4",
    ]
    return args, calls, entry


def test_review_round_trip_and_resume(tmp_path, trial):
    args, calls, _entry = trial
    out = tmp_path / "out"
    folder = out / MATCH
    assert batch.main(args) == 0
    report = batch.read(out / "report.json")
    assert report["matches"] == []
    audit = report["jobs"][0]["participation"]
    assert audit["whole"]["teams"]["1"]["state"] == "moving"
    assert audit["extra"]["teams"]["2"]["state"] == "unknown"
    assert report["jobs"][0]["status"] == "unscored"
    blind = batch.read(folder / "blind.json")
    diagnostic = batch.read(folder / "diagnostic.json")
    assert len(blind["items"]) == 4
    assert not {r["frame"] for r in blind["items"]} & {
        r["frame"] for r in diagnostic["items"]
    }
    html = (folder / "blind.html").read_text()
    assert "image/jpeg;base64" in html and "field_pos" not in html
    path = tmp_path / f"{MATCH}-blind.json"
    save(path, {"id": blind["id"], "labels": {"0": None}})
    assert batch.main([*args, "--labels", str(tmp_path)]) == 0
    assert not batch.read(out / "report.json")["matches"]
    labels = {"0": None, "1": [12, 10], "2": [13, 10], "3": [14, 10]}
    save(path, {"id": blind["id"], "labels": labels})
    assert batch.main([*args, "--labels", str(tmp_path)]) == 0
    assert batch.main(args) == 0
    report = batch.read(out / "report.json")
    assert report["jobs"][0]["cached"] and len(calls) == 1
    assert len(report["events"]) == 5
    assert all(
        r["samples"] == 3 and r["source"] == "blind" and r["wrong_s"] is None
        for r in report["matches"]
    )
    save(path, {"id": diagnostic["id"], "labels": labels})
    assert batch.main([*args, "--labels", str(tmp_path)]) == 1
    assert "wrong review packet" in batch.read(out / "report.json")["jobs"][0]["error"]
    (folder / "solution/paths.json").write_text("{}")
    assert batch.main(args) == 1
    assert (
        "cached output changed" in batch.read(out / "report.json")["jobs"][0]["error"]
    )


def test_truth_and_failure_isolation(tmp_path, trial):
    args, calls, entry = trial
    meta = batch.read(tmp_path / "meta.json")
    info = batch.video_info(tmp_path / "video.avi", 10, meta["frames"])
    doc = batch.gt.new_gt(MATCH, "2026demo", "1", "blue", 1, info, match_t0_frame=0)
    doc["keyframes"] = [
        {
            "frame": t,
            "uv": [10 + t, 10],
            "field_xy": [1 + t / 10, 1],
            "state": "visible",
        }
        for t in range(11)
    ]
    folder = tmp_path / MATCH
    folder.mkdir()
    path = folder / "1.json"
    save(path, doc)
    entry["gt_dir"] = str(tmp_path)
    save(tmp_path / "plan.json", [dict(entry, match="2026else_qm1"), entry])
    assert batch.main(args) == 1
    report = batch.read(tmp_path / "out/report.json")
    assert [j["status"] for j in report["jobs"]] == ["failed", "scored"]
    base, measured, whole, *_ = report["matches"]
    assert whole["right"] == 1 and whole["right_pp"] > 0 and base["source"] == "human"
    assert measured["samples"] == base["samples"] and calls == [1]
    assert batch.read(tmp_path / "out" / MATCH / "changes.json")
    doc["video"]["fingerprint"] = "other"
    save(path, doc)
    with pytest.raises(ValueError, match="recording"):
        batch.truth(entry, None, dict(info, fingerprint="expected"), ROSTER)


def test_sampling_and_bad_clicks():
    frames = [{"frame_num": i, "robots": []} for i in range(100)]
    arms = {"delivered": {"frames": frames}}
    first = review.sample(arms, ROSTER, "sha", 42, 10, 6)
    assert not first["diagnostic"]
    arms["whole"] = {
        "frames": [
            dict(f, robots=[{"team_number": "1", "field_pos": [1, 2]}]) for f in frames
        ]
    }
    second = review.sample(arms, ROSTER, "sha", 42, 10, 6)
    assert first["blind"] == second["blind"] and len(second["diagnostic"]) == 6
    packet = review.packet(MATCH, "blind", "sha", first["blind"], ROSTER)
    for bad in ([1, -1], [0, float("nan")], ["2", 1], True):
        with pytest.raises(ValueError, match="pixel"):
            review.import_labels(
                packet,
                {"id": packet["id"], "labels": {"0": bad}},
                None,
                {"width": 100, "height": 100},
            )


def test_no_event_leakage(tmp_path, trial):
    args, _, entry = trial
    save(
        tmp_path / "plan.json",
        [entry, dict(entry, match="2026demo_qm2", split="development")],
    )
    with pytest.raises(SystemExit):
        batch.main(args)


def test_browser_click_resume_export(tmp_path, trial):
    from playwright.sync_api import sync_playwright

    args, _, _ = trial
    assert batch.main(args) == 0
    path = tmp_path / "out" / MATCH / "blind.html"
    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        page = browser.new_page()
        page.goto(path.as_uri())
        page.wait_for_function("document.querySelector('canvas').width === 160")
        page.locator("canvas").click(position={"x": 100, "y": 100})
        page.keyboard.press("ArrowRight")
        page.keyboard.press("u")
        with page.expect_download() as download:
            page.get_by_text("Export labels").click()
        dest = tmp_path / download.value.suggested_filename
        download.value.save_as(dest)
        labels = batch.read(dest)["labels"]
        assert labels["1"] is None and len(labels["0"]) == 2
        page.reload()
        page.locator("input").set_input_files(dest)
        page.get_by_text("2 answered", exact=False).wait_for(timeout=3000)
        browser.close()
    assert batch.main([*args, "--labels", str(tmp_path)]) == 0


def test_diagnostic_is_separate_and_no_truth_from_abstentions(tmp_path, trial):
    args, _, _ = trial
    assert batch.main(args) == 0
    out = tmp_path / "out"
    for kind in ("blind", "diagnostic"):
        packet = batch.read(out / MATCH / f"{kind}.json")
        labels = {
            str(i): None if kind == "blind" else [12, 10]
            for i in range(len(packet["items"]))
        }
        save(tmp_path / f"{MATCH}-{kind}.json", {"id": packet["id"], "labels": labels})
    assert batch.main([*args, "--labels", str(tmp_path)]) == 0
    report = batch.read(out / "report.json")
    assert report["jobs"][0]["status"] == "unscored"
    assert {row["source"] for row in report["events"]} == {"diagnostic"}


def test_invalid_capture_and_clock(tmp_path, trial):
    args, calls, _entry = trial
    bundle = tmp_path / "bundle"
    data = batch.read(bundle / "manifest.json")
    data["summary"]["reader_failed"] = True
    save(bundle / "manifest.json", data)
    assert batch.main(args) == 1
    assert (
        "degraded capture"
        in batch.read(tmp_path / "out/report.json")["jobs"][0]["error"]
    )
    data["summary"]["reader_failed"] = False
    data["fps"] = 30
    save(bundle / "manifest.json", data)
    assert batch.main(args) == 1
    data["fps"] = 10
    save(bundle / "manifest.json", data)
    (bundle / "00000.jsonl.gz").write_bytes(b"corrupt")
    assert batch.main(args) == 1
    assert "checksum" in batch.read(tmp_path / "out/report.json")["jobs"][0]["error"]
    assert not calls


def test_simulation_reference_and_alignment(tmp_path, trial):
    args, calls, entry = trial
    meta = batch.read(tmp_path / "meta.json")
    info = batch.video_info(tmp_path / "video.avi", 10, meta["frames"])
    doc = batch.gt.new_gt(MATCH, "2026demo", "1", "blue", 1, info, match_t0_frame=0)
    doc["source"] = {"kind": "manta_sim_truth"}
    doc["keyframes"] = [
        {
            "frame": t,
            "uv": [10 + t, 10],
            "field_xy": [1 + t / 10, 1],
            "state": "visible",
            "src": "sim",
        }
        for t in range(11)
    ]
    (tmp_path / MATCH).mkdir()
    save(tmp_path / MATCH / "1.json", doc)
    entry["gt_dir"] = str(tmp_path)
    save(tmp_path / "plan.json", [entry])
    assert batch.main(args) == 0
    report = batch.read(tmp_path / "out/report.json")
    assert {r["source"] for r in report["events"]} == {"simulation"}
    doc["match_t0_frame"] = 1
    save(tmp_path / MATCH / "1.json", doc)
    assert batch.main(args) == 1
    assert (
        "shifted auto" in batch.read(tmp_path / "out/report.json")["jobs"][0]["error"]
    )
    assert calls == [1]


def test_event_weighting_and_regression():
    rows = []
    for source, n, right in [("blind", 2, 0.5), ("blind", 10, 1), ("diagnostic", 2, 0)]:
        rows.append(
            {
                "event": "2026demo",
                "split": "holdout",
                "arm": "whole",
                "source": source,
                "samples": n,
                "right": right,
                "right_pp": (right - 0.6) * 100,
                "wrong": 0,
                "wrong_pp": 0,
                "tracked": 1,
                "tracked_pp": 0,
                "strict": 0,
                "strict_pp": 0,
                "regression": right < 0.6,
            }
        )
    blind, diagnostic = batch.summarize(rows)
    assert blind["matches"] == 2 and blind["samples"] == 12 and blind["right"] == 0.75
    assert blind["regressions"] == 1 and diagnostic["right"] == 0


def test_discover_only_unique_final_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, "RUNS", tmp_path)
    for name in ["a", "b"]:
        folder = tmp_path / name
        (folder / "bundle").mkdir(parents=True)
        save(
            folder / "job.json", {"job_id": name, "match_key": MATCH, "status": "done"}
        )
        save(folder / "bundle/manifest.json", {})
        if name == "a":
            assert batch.discover(MATCH) == folder
    with pytest.raises(ValueError, match="2 captured runs"):
        batch.discover(MATCH)


def test_native_scan_grid_must_match_tracker_and_confidence_is_required(
    tmp_path, trial
):
    args, _, entry = trial
    entry["extra"] = False
    del entry["coverage_reads"], entry["corner_reads"]
    save(tmp_path / "plan.json", [entry])
    f = tmp_path / "reads.json"
    data = batch.read(f)
    data["sampled_frames"] = list(range(1, 12))
    save(f, data)
    assert batch.main(args) == 1
    report = tmp_path / "out/report.json"
    assert "standard panel packet" in batch.read(report)["jobs"][0]["error"]
    data["sampled_frames"] = list(range(11))
    for read in data["reads"]:
        read["p"] = 0.25
    save(f, data)
    assert batch.main(args) == 0
    audit = batch.read(report)["jobs"][0]["participation"]["whole"]
    assert audit["off_grid_tracker_frames"] == 0
    assert audit["teams"]["1"]["state"] == "unknown"
    assert audit["teams"]["1"]["rejected"]["weak"] == 6


def test_participation_mode_is_part_of_cache_key(tmp_path, trial):
    args, calls, entry = trial
    entry["participation"] = "weighted"
    save(tmp_path / "plan.json", [entry])
    assert batch.main(args) == 0
    report = tmp_path / "out/report.json"
    audit = batch.read(report)["jobs"][0]["participation"]["whole"]
    assert audit["mode"] == "weighted" and audit["weighted_version"] == 2
    assert audit["pair_window_s"] == 1.2
    assert audit["age_penalty_per_s"] == 0.12
    entry["participation"] = "conservative"
    save(tmp_path / "plan.json", [entry])
    assert batch.main(args) == 1
    assert "inputs or code changed" in batch.read(report)["jobs"][0]["error"]
    assert calls == [1]


def test_legacy_scan_must_cover_every_period():
    frames = [271, 277, 1830, 1836]
    packet = {"version": 1, "step": 6}
    with pytest.raises(ValueError, match="Stale panel scan misses 2 tracker frames"):
        batch.wm.validate_native_grid(packet, frames)
    batch.wm.validate_native_grid(packet, [270, 276, 1830, 1836])
    batch.wm.validate_native_grid(dict(packet, sampled_frames=frames), frames)
    for bad in (None, frames[2:], [270, 276, 1830, 1836]):
        with pytest.raises(ValueError, match="standard panel packet"):
            batch.wm.validate_native_grid(dict(packet, sampled_frames=bad), frames)


def test_panel_cli_uses_delivered_frames_across_stride_restart(tmp_path, monkeypatch):
    from scripts import hindsight_panels as native

    frames = [271, 277, 1830, 1836]
    bundle = {"delivered": [[{"frame_num": f} for f in frames]]}
    video = tmp_path / "capture.mp4"
    video.write_bytes(b"test capture")
    meta = {
        "match": MATCH,
        "video_sha256": batch.h.file_hash(video),
        "roster": ROSTER,
        "skip": 6,
    }
    monkeypatch.setattr(batch.h, "HOME", tmp_path)
    monkeypatch.setattr(native.capture, "load_bundle", lambda path: (meta, bundle))
    monkeypatch.setattr(native, "layout", lambda *_: {})
    seen = {}
    monkeypatch.setattr(native, "extract", lambda *args, **kwargs: seen.update(kwargs))
    monkeypatch.setattr(
        "sys.argv",
        [
            "hindsight_panels",
            "--video",
            str(video),
            "--bundle",
            str(tmp_path / "bundle"),
            "--layout-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "scan.json"),
        ],
    )
    before = native.os.umask(0o077)
    try:
        native.main()
    finally:
        native.os.umask(before)
    assert seen["source_frames"] == frames and seen["step"] == 6
