"""Time the one-pass engine and score it against hand labels.

    python -m scripts.onepass.bench OUT.json [match ...] [--no-corner-robots]
"""

import argparse
import json
import pickle
import time
from collections import Counter
from pathlib import Path

from scripts.onepass import engine


def dense(key, result, fps, fingerprint):
    """[correct, wrong, unnamed, missed] at 1 m and 0.5 m on the hand-tracked grid."""
    from web.field.gt_scoring import replay_from_meta, score_match

    docs = [json.loads(p.read_bytes()) for p in sorted((Path("data/eval/ground_truth") / key).glob("*.json"))]
    out = {}
    for radius in (1, 0.5):
        track = replay_from_meta(result, src_fps=fps, fingerprint=fingerprint)
        count = Counter()
        for robot in score_match(docs, track, details=True, match_key=key, match_radius_m=radius)["robots"]:
            for s in robot["samples"]:
                if s["processed"] and s["state"] == "visible":
                    count["miss" if s["slot"] is None else "blank" if s["team"] is None
                          else "ok" if s["team"] == robot["team"] else "wrong"] += 1
        out[str(radius)] = [count[k] for k in ("ok", "wrong", "blank", "miss")]
    return out


def spots(marks, result):
    """The same counts at 1 m on independent spot checks, matched one to one by distance."""
    from scripts.teacher.score_sprint_tracks import assignments

    frames = {f["frame_num"]: f["robots"] for f in result["frames"]}
    count = Counter()
    for f, truth in marks.items():
        if f not in frames:
            f = min(frames, key=lambda n: abs(n - f))
        hits = assignments(truth, frames[f], 1)
        for team in truth:
            guess = hits[team][0].get("team_number") if team in hits else None
            count["miss" if team not in hits else "blank" if guess is None
                  else "ok" if str(guess) == team else "wrong"] += 1
    return {"1": [count[k] for k in ("ok", "wrong", "blank", "miss")]}


BURNS = Path(".parallax-dev/numbers/sprint-tracks")


def sources():
    """(set, match, cameras, end of corner layout, scorer) for all 13 labelled broadcasts."""
    from scripts.teacher.corner_bridge_benchmark import inputs
    from scripts.teacher.corner_unseen import targets
    from scripts.teacher.corner_visibility_audit import CUTOFF
    from scripts.teacher.score_sprint_tracks import reference
    from web.field.calibration import CameraCalibration

    for tag, match, _, main_cam, corners in inputs():
        key = match["key"]
        cameras = {"main": main_cam, **corners}
        if tag == "whole":
            def score(r, key=key, m=match):
                return dense(key, r, m["fps"], m["fingerprint"])
        else:
            def score(r, m=match):
                return spots(targets(m), r)
        yield "tracks" if tag == "whole" else "unseen", match, cameras, CUTOFF.get(key), score
    plan, periods = (json.loads((BURNS / "source" / f"{n}.json").read_text()) for n in ("plan", "periods"))
    for key, match in plan.items():
        camera = CameraCalibration.from_json(json.loads((BURNS / "cal" / f"{key}.json").read_text()))
        match = {**match, "key": key, "ranges": [periods[key]], "periods": []}
        marks = reference(BURNS / "label" / key, match, camera)
        yield "burns", match, {"main": camera}, None, lambda r, marks=marks: spots(marks, r)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("matches", nargs="*", help="Match keys or sets: tracks, unseen, burns")
    p.add_argument("--no-corner-robots", action="store_true")
    p.add_argument("--main")
    p.add_argument("--corner")
    p.add_argument("--unified", help="One detector for every view, robots and bumpers together")
    p.add_argument("--main-size", type=int, default=960)
    p.add_argument("--fields", nargs="*", default=[], choices=["main", "corners"], help="Deinterlace these for --unified")
    p.add_argument("--cloth-conf", type=float, help="Bumper confidence for --unified")
    p.add_argument("--embedder", help="Another S4-format appearance checkpoint")
    p.add_argument("--fast", action="store_true", help="Overlap the stages")
    p.add_argument("--save", type=Path, help="Keep perception results for CPU replays")
    p.add_argument("--replay", type=Path, help="Skip the GPU and reuse saved perception")
    a = p.parse_args()
    names = {k: v for k, v in (("main", a.main), ("corner", a.corner), ("unified", a.unified)) if v}
    models = None if a.replay else engine.Models(**names, main_size=a.main_size, fields=a.fields, cloth_conf=a.cloth_conf, raw=a.fast, embedder=a.embedder)
    observe = engine.observe_fast if a.fast else engine.observe
    warm, rows, total = bool(a.replay), {}, {}
    for group, match, cameras, until, score in sources():
        key = match["key"]
        if a.matches and key not in a.matches and group not in a.matches:
            continue
        kw = {"until": until, "corner_robots": not a.no_corner_robots}
        if not warm:
            r = match["ranges"][0]
            observe({**match, "ranges": [[r[0], r[0] + 120]]}, cameras, models, **kw)
            warm = True
        start = time.perf_counter()
        if a.replay:
            obs, clock = pickle.loads((a.replay / f"{key}.pkl").read_bytes()), engine.Clock()
        else:
            obs, clock = observe(match, cameras, models, **kw)
        seen = time.perf_counter()
        trace, packed = engine.assemble(obs, cameras, corners=not a.no_corner_robots)
        result = engine.solve(match, trace, packed, obs["panels"], obs["roster"])
        end = time.perf_counter()
        if a.save:
            a.save.mkdir(parents=True, exist_ok=True)
            (a.save / f"{key}.pkl").write_bytes(pickle.dumps(obs))
        rows[key] = {"set": group, "wall_s": round(end - start, 2), "solve_s": round(end - seen, 2),
                     "ticks": len(trace), "views": len(cameras), "score": score(result),
                     "stages": {k: round(v, 2) for k, v in sorted(clock.spent.items(), key=lambda x: -x[1])}}
        print(key, json.dumps(rows[key]), flush=True)
        a.out.write_text(json.dumps(rows, indent=1))
        for radius, c in rows[key]["score"].items():
            sums = total.setdefault((group, radius), [0, 0, 0, 0])
            sums[:] = [x + y for x, y in zip(sums, c, strict=True)]
    for (group, radius), c in total.items():
        print(f"{group:7} {radius:>3} m  correct {c[0]}/{sum(c)} = {c[0] / sum(c):.2%}  wrong {c[1]}  unnamed {c[2]}  missed {c[3]}")


if __name__ == "__main__":
    main()
