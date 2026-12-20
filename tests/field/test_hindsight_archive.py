import json
from dataclasses import replace

import pytest

from scripts import hindsight as cli
from web.field.hindsight import archive, fragments
from web.field.hindsight.evaluate import paired
from web.field.hindsight.evidence import Assignment, Config


def meta():
    return {
        "summary": {
            "periods": [
                {
                    "label": "auto",
                    "start_frame": 0,
                    "end_frame": 10,
                    "start_seconds": 1,
                    "end_seconds": 0,
                    "true_start_frame": 0,
                },
                {
                    "label": "teleop",
                    "start_frame": 30,
                    "end_frame": 40,
                    "start_seconds": 1,
                    "end_seconds": 0,
                },
            ],
            "fps": 1,
            "frame_count": 4,
            "processing_ranges": [[0, 10], [30, 40]],
        },
        "frames": [
            {
                "frame_num": t,
                "i": i,
                "robots": [
                    {"slot": "R1", "alliance": "red", "team_number": "7", "field_pos": [sign, 0]},
                    {"slot": "B2", "alliance": "blue", "team_number": None, "field_pos": [-sign, 0]},
                ],
            }
            for i, (t, sign) in enumerate([(0, -1), (10, -1), (30, 1), (40, 1)])
        ],
    }


def test_gap_all_four_successors_and_camera():
    cfg = Config(max_gap=2.1)
    samples, rows = archive.observations(meta(), 10)
    assert samples[2].seconds == 3 and samples[2].index == 2
    assert samples[0].clock == ("auto", 0, 1)
    fs = fragments.build(rows[::-1], [], [], cfg)
    assert len(fs) == 4
    assert {(e.left, e.right) for e in fragments.graph(fs, cfg)} == {(0, 2), (0, 3), (1, 2), (1, 3)}
    assert fragments.graph(fs, Config()) == []
    assert len(fragments.build(rows, [], [10], cfg)) == 6
    assert (
        "camera"
        in fragments.build(
            [replace(r, view="main" if r.sample.frame == 0 else "side") for r in rows], [], [], cfg
        )[2].reasons
    )


def test_continuous_slot_crossing_with_ambiguous_middle():
    data = meta()
    for i, frame in enumerate(data["frames"]):
        frame["frame_num"] = i
        for j, row in enumerate(frame["robots"]):
            row["field_pos"] = [(-1) ** j * (0.3 if i in (1, 2) else 1.3), 0]
    _, rows = archive.observations(data, 10)
    fs = fragments.build(rows, [], [], Config())
    assert [f.first.sample.frame for f in fs] == [0, 0, 2, 2, 3, 3]
    assert all("encounter" in f.reasons for f in fs[2:])
    assert len([e for e in fragments.graph(fs, Config()) if e.left in (0, 1)]) == 4


def test_interval_filter_and_duplicate_rows():
    cfg = Config()
    data = meta()
    _, rows = archive.observations(data, 10)
    fs = fragments.build(rows, [], [], cfg)
    a = Assignment("R1", 0, 10, "7", "window_digits")
    rejected = [replace(a, source=src) for src in ("window_fill", "window_elim", "manual", "votes")]
    reads, counts = archive.retained(
        data,
        fs,
        [a, *rejected, replace(a, end=40), replace(a, team="3"), replace(a, end=35)],
        ("7", "3"),
        cfg,
    )
    assert len(reads) == 1 and reads[0].team == "7"
    assert counts["ambiguous_cut"] == counts["conflict"] == counts["missing_bounds"] == 1
    data["frames"][0]["robots"].append(data["frames"][0]["robots"][0])
    _, rows = archive.observations(data, 10)
    fs = fragments.build(rows, [], [], cfg)
    assert len({r.key for f in fs for r in f.rows}) == 9
    assert archive.retained(data, fs, [a], ("7",), cfg) == ([], {"duplicate_slot": 1})
    assert fs[0].first.raw == fs[2].first.raw and fs[0].first.raw


def test_boundaries_prefer_exact(tmp_path):
    path = tmp_path / "diagnostic.jsonl"
    assert archive.boundaries(path, Config()) == ([], "missing")
    path.write_text(json.dumps({"type": "identity_reject", "frame": 10, "slot_id": 2}) + "\n")
    assert archive.boundaries(path, Config())[1] == "reconstructed"
    with path.open("a") as file:
        file.write(json.dumps({"type": "slot_boundary", "frame": 30, "slot_id": 1, "kinds": ["seed"]}))
    cuts, mode = archive.boundaries(path, Config())
    assert mode == "exact" and len(cuts) == 1 and cuts[0].frame == 30 and cuts[0].slot == "B2"


def test_health_and_alignment():
    row = {"status": "complete", "blue_teams": '["1","2","3"]', "red_teams": '["4","5","6"]'}
    roster = {str(k): "blue" if k < 4 else "red" for k in range(1, 7)}
    summary = {
        "timings": {"sam3_tracking": 1},
        "window_labels": {"windows": 3},
        "calibration_version": "x",
    }
    cli.health(row, summary, roster)
    for r, s, teams in [
        ({**row, "status": "running"}, summary, roster),
        (row, summary, {}),
        (row, {**summary, "stopped": True}, roster),
        (row, {**summary, "tracking_backend_used": "kalman"}, roster),
        (row, {**summary, "window_labels": {"windows": 3, "request_errors": 1}}, roster),
        (row, {**summary, "window_labels": {"windows": 3, "deadline_partial": "lineup"}}, roster),
    ]:
        with pytest.raises(ValueError):
            cli.health(r, s, teams)
    docs = [{"video": {"fingerprint": "fp", "fps": 10}, "match_t0_frame": 0}]
    cli.validate_source(meta(), 10, "fp", docs)
    for fp in (None, "mismatch"):
        with pytest.raises(ValueError):
            cli.validate_source(meta(), 10, fp, docs)
    shifted = meta()
    shifted["frames"][2]["frame_num"] += 1
    with pytest.raises(ValueError):
        cli.validate_source(shifted, 10, "fp", docs)


def test_private_immutable_and_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "HOME", tmp_path / "private")
    with pytest.raises(ValueError):
        cli.save(tmp_path / "web/replays/abc/meta.json", {})
    p = cli.HOME / "archive.json"
    data = {"schema": 1, "config": cli.asdict(Config()), "entries": [{"content": "x"}] * 2}
    cli.save(p, data)
    with pytest.raises(ValueError, match="repeated"):
        cli.solve(cli.argparse.Namespace(manifest=p))
    with pytest.raises(FileExistsError):
        cli.save(p, {})
    p.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        cli.load(p, cli.digest(data))


def test_comparison_refuses_lost_samples():
    with pytest.raises(ValueError, match="unpaired"):
        paired(
            {
                "baseline": {"robots": [], "headline": {"coverage": 1}},
                "other": {"robots": [], "headline": {"coverage": 0.99}},
            },
            {},
            {},
        )


def test_packet_to_report_and_masked_control(tmp_path, monkeypatch):
    """Exercise the same artifact boundary used by a detached CPU worker."""
    from argparse import Namespace

    from web.field.hindsight import evaluate
    from web.field.hindsight.evidence import SCHEMA

    monkeypatch.setattr(cli, "HOME", tmp_path)
    saved = meta()
    saved["frames"][1]["robots"].append({"slot": "R3", "team_number": "8", "field_pos": None})
    truth = {
        "team": "7",
        "alliance": "blue",
        "station": 1,
        "match_t0_frame": 0,
        "video": {"fps": 10, "fingerprint": "fixture"},
        "keyframes": [
            {"frame": f["frame_num"], "state": "visible", "field_xy": f["robots"][0]["field_pos"]}
            for f in saved["frames"]
        ],
    }
    packet = {
        "meta": saved,
        "roster": {"7": "blue", "8": "red"},
        "fps": 10,
        "fingerprint": "fixture",
        "evaluation": [truth],
        "epochs": [],
        "boundaries": [],
        "assignments": [cli.asdict(Assignment("R1", a, a + 10, "7", "window_digits")) for a in (0, 30)],
    }
    match = "2026cur_qm8"
    orig = evaluate.score(packet, match, saved, "full", 1.0)
    content = cli.digest({k: v for k, v in packet.items() if k != "evaluation"})
    entry = {
        "match": match,
        "content": content,
        "packet": cli.digest(packet),
        "baseline": cli.digest(cli.subset(orig, "robots aggregate identity window")),
    }
    manifest = tmp_path / "test.json"
    cfg = cli.asdict(Config())
    cli.save(manifest, {"entries": [entry], "config": cfg, "schema": SCHEMA})
    cli.save(tmp_path / "test.inputs" / (content + ".json"), packet)
    run = tmp_path / "run"
    dest = run / ("00-" + match)
    cli.save(run / "config.json", cfg)
    result = cli.one_run((manifest, entry, dest, Config(), True, []))
    assert result["status"] == "optimal"
    assert cli.load(dest / "candidate/solution.json")["unpositioned"] == [[10, 2]]
    shadow = cli.load(dest / "candidate/meta.json")
    assert shadow["frames"][1]["robots"][2]["team_number"] is None
    assert saved["frames"][1]["robots"][2]["team_number"] == "8"
    cli.save(
        run / "index.json",
        {
            "manifest": manifest.name,
            "checksum": cli.digest(cli.load(manifest)),
            "results": [result],
            "config": cli.digest(cfg),
        },
    )
    args = Namespace(run=run, report=run / "report.md")
    cli.compare(args)
    report = cli.load(run / "report.json")[0]["scores"]
    assert len(report) == 4
    assert report["full/1.0"]["pooled"]["candidate"]["counts"]["n_correct"] == 4
    with pytest.raises(ValueError, match="fresh"):
        cli.compare(args)
    def disconnected(*args, **kwargs):
        raise BrokenPipeError()

    monkeypatch.setattr(cli, "print", disconnected, raising=False)
    masked = cli.one_run(
        (manifest, entry, tmp_path / "masked", Config(), True, ["R1/0-10/window_digits"])
    )
    assert cli.load(tmp_path / "masked/result.json") == masked
    assert masked["status"] == "incomplete" and "inconclusive" in masked["error"]


def test_recall_distinguishes_available_and_pruned_links():
    from web.field.hindsight.evaluate import paths

    saved = meta()
    samples = [{"rf": f["frame_num"], "slot": "R1", "state": "visible"} for f in saved["frames"]]
    base = {"robots": [{"team": "7", "samples": samples}]}
    graph = {
        "fragments": [
            {"id": i, "rows": [(f["frame_num"], j) for j in range(2)]}
            for i, f in enumerate(saved["frames"])
        ],
        "links": [{"left": 0, "right": 1}, {"left": 2, "right": 3}],
    }
    solution = {"paths": {"p": {"intervals": [{"fragment": 0}, {"fragment": 1}]}}}
    result = paths(base, {"meta": saved, "fps": 100}, graph, solution)
    assert (result["retained"], result["pruned"], result["available_lost"]) == (1, 1, 1)
