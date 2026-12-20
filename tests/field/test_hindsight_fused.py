"""A later crop can rescue an earlier, unassigned detection. Slots cannot confer names."""

from collections import defaultdict
from copy import deepcopy

import pytest

from web.field.hindsight.fused import FusedConfig, solve


def fixture():
    meta = {
        "summary": {
            "output_center_push": {
                "m": 0.4,
                "segments": [{"from_frame": 0, "until_frame": 10, "camera_xy": [0, 0]}],
            }
        },
        "fps": 5,
        "roster": {"123": "blue", "456": "red"},
    }
    bundle = defaultdict(list)
    frames = []
    for n in range(5):
        rec = {
            "frame": n,
            "early": False,
            "events": [],
            "tracks": [{"slot": 0, "state": "visible"}],
            "assigned": {} if n == 1 else {"0": 0},
            "raw": [],
            "fusion": [],
            "dets": [],
        }
        for j, x in enumerate([2 + n * 0.1, 9] if n == 1 else [2 + n * 0.1]):
            name = f"{n}-{j}"
            rec["raw"].append({"id": name + "raw", "pos": [x, 0]})
            rec["fusion"].append(
                {"id": name + "fuse", "pos": [x, 0], "parents": [name + "raw"]}
            )
            rec["dets"].append(
                {
                    "id": name,
                    "parents": [name + "fuse"],
                    "pos": [x, 0],
                    "track_id": j,
                    "color": "blue",
                }
            )
        frames.append(
            {
                "frame_num": n,
                "robots": [
                    {"slot": "B1", "field_pos": [2 + n * 0.1, 0], "team_number": "456"}
                ],
            }
        )
        rec["unassigned"] = [
            d["id"] for i, d in enumerate(rec["dets"]) if str(i) not in rec["assigned"]
        ]
        bundle["update"].append(rec)
    bundle["provisional"] = [frames]
    bundle["delivered"] = [deepcopy(frames)]
    bundle["digits"] = [
        {
            "wid": 1,
            "samples": [{"k": 1, "obs": "4-0", "frame": 4, "tile": "crop"}],
            "slot": "B1",
            "s1": [{"123": 0.98}],
            "source": "s1",
        }
    ]
    return meta, bundle


def test_recover_and_reject_without_reusing_slot_names():
    meta, bundle = fixture()
    result = solve(meta, bundle, FusedConfig())
    assert result["rejected"] == 2
    arms = result["arms"]
    assert arms["restricted"]["frames"][1]["robots"] == []
    assert arms["forward"]["frames"][1]["robots"] == []
    (row,) = arms["free"]["frames"][1]["robots"]
    assert row["obs"] == "1-0" and row["team_number"] == "123"
    assert row["observed"] == (2.1, 0) and row["field_pos"] == [2.5, 0.0]
    assert row["slot"] == arms["free"]["frames"][-1]["robots"][0]["slot"]
    assert arms["delivered"]["frames"][1]["robots"][0]["field_pos"] == [2.1, 0]
    assert arms["forward"]["frames"][0]["robots"][0]["team_number"] == "456"


def test_bad_grid_and_unassigned_reads_are_quarantined():
    meta, bundle = fixture()
    w = bundle["digits"][0]
    w["samples"].append({"k": 2, "obs": "1-0", "frame": 1, "tile": "new"})
    w["s1"].append({"456": 1.0})
    bundle["lineup"].append(
        {
            "letters": {"A": "456"},
            "answers": [{"wid": 1, "scores": {"A": 1.0}, "fingerprint": "grid"}],
        }
    )
    result = solve(meta, bundle, FusedConfig())
    assert result["counts"]["unbound"] == 2
    bundle["update"][1]["assigned"] = {"0": 0}
    bundle["update"][2]["events"] = [{"event": "seed", "slot_id": 0}]
    result = solve(meta, bundle, FusedConfig())
    assert result["counts"]["mixed_grid"] == 1
    assert (
        len({r["robots"][0]["slot"] for r in result["arms"]["forward"]["frames"]}) == 2
    )


def test_invalid_parent_and_missing_evidence_fail_closed():
    meta, bundle = fixture()
    with pytest.raises(ValueError, match="evidence"):
        solve(meta, bundle, FusedConfig(), ["crop"])
    bundle["update"][1]["dets"][1]["parents"] = ["1-0fuse"]
    with pytest.raises(ValueError, match="lineage"):
        solve(meta, bundle, FusedConfig())


def test_sample_pairing_keeps_empty_frames_and_never_credits_coasts():
    from web.field.hindsight.fused_score import comparison

    meta, bundle = fixture()
    meta.update(match="2026cur_qm8", fingerprint="test")
    meta["summary"].update(
        processing_ranges=[[0, 4]],
        periods=[{"label": "auto", "start_frame": 0, "end_frame": 4}],
    )
    docs = [
        {
            "team": "123",
            "video": {"fps": 5, "fingerprint": "test"},
            "keyframes": [
                {"frame": i, "state": "visible", "field_xy": [2.4 + 0.1 * i, 0]}
                for i in range(5)
            ],
        }
    ]
    arms = solve(meta, bundle, FusedConfig())["arms"]
    res = comparison(meta, bundle, arms, docs, "full", 1.0)
    assert res["headlines"]["free"]["coverage"] == 1
    assert res["headlines"]["forward"]["coverage"] < 1
    assert any(c["recovered"] for c in res["cases"])
    arms["free"]["summary"] = {**meta["summary"], "processing_ranges": [[2, 4]]}
    with pytest.raises(ValueError, match="unpaired"):
        comparison(meta, bundle, arms, docs, "full", 1.0)


def test_superseded_and_reaped_measurements_are_only_candidates():
    from web.field.hindsight.fused import measured

    rec = {
        "assigned": {"3": 0, "2": 0, "1": 4},
        "tracks": [{"slot": 0, "state": "visible"}],
    }
    assert measured(rec) == {2: 0}


def test_fast_motion_is_revisable_without_discarding_the_candidate():
    from web.field.hindsight.evidence import Observation, Sample
    from web.field.hindsight.fragments import graph
    from web.field.hindsight.fused import RevisitFastLinks, fragments

    groups = [
        [Observation(Sample(i, 5, i, None), 0, str(i), (x, 0), "observed")]
        for i, x in enumerate((0, 0.1, 1.4, 1.5))
    ]
    dets = {str(i): {"track_id": 2, "color": "red"} for i in range(4)}
    assert len(fragments(groups, dets, FusedConfig())) == 1
    cfg = RevisitFastLinks()
    parts = fragments(groups, dets, cfg)
    assert [len(f.rows) for f in parts] == [2, 2]
    assert [(e.left, e.right) for e in graph(parts, cfg)] == [(0, 1)]


def test_eval_root_never_reaches_solver(monkeypatch, tmp_path):
    from scripts import hindsight as h, hindsight_fused as run
    from types import SimpleNamespace
    from web.field.hindsight import fused
    meta,bundle=fixture()
    meta.update(id="test",match="2026pilot_qm1",fingerprint="fp",chunks=[],
                reader={"s1":"model"},config={"tracking_backend":"sam3"},video_sha256="a")
    meta["summary"].update(frame_count=5,fps=5,periods=[
        dict(label="auto",start_frame=0,true_start_frame=0),dict(label="teleop",end_frame=4)],
        processing_ranges=[[0,4]],calibration_version="epoch",tracking_backend_used="sam3",
        window_labels={"windows":1},timings={"sam3_tracking":3},warnings=0)
    monkeypatch.setattr(h,"HOME",tmp_path)
    monkeypatch.setattr(run.capture,"load_bundle",lambda p:deepcopy((meta,bundle)))
    monkeypatch.setattr(run.capture,"verify",lambda m,b:{"frames":5})
    (tmp_path/"manifest.json").write_text("{}")
    monkeypatch.setattr(run.fused_score,"evaluate",lambda *a:{"full-1.0":{"headlines":{},"cases":[]}})
    original=fused.solve
    received=[]
    def spy(m,b,c,hide):
        received.append(deepcopy((m,b,c,hide)))
        return original(m,b,c,hide)
    monkeypatch.setattr(fused,"solve",spy)
    for i in (1,2):
        gt=tmp_path/f"truth{i}"
        docs=[dict(team=t,alliance=a,match_key=meta["match"],match_t0_frame=0,
                   video=dict(frame_count=5,fps=5,fingerprint="fp"),calibration={"main":"epoch"},
                   source={"kind":"manta_sim_truth"},
                   keyframes=[dict(frame=n,src="sim",field_xy=[i,n]) for n in range(5)])
              for t,a in meta["roster"].items()]
        for doc in docs:
            h.save(gt/meta["match"]/(doc["team"]+".json"),doc)
        run.run(SimpleNamespace(bundle=tmp_path,gt_dir=gt,out=tmp_path/str(i),budget_s=20,
                                repeat=False,hide_read=[],revisit_fast_links=False))
    assert received[0]==received[1]
    a,b=[h.load(tmp_path/str(i)/"report.json") for i in (1,2)]
    assert a["truth"]!=b["truth"] and a["solution"]==b["solution"]
    for broken in ([],docs[:1],docs[:1]*2):
        with pytest.raises(ValueError):
            run.validate(meta,bundle["delivered"][0],broken)
    docs[0]["keyframes"][2]["frame"]=3
    with pytest.raises(ValueError,match="shifted"):
        run.validate(meta,bundle["delivered"][0],docs)
