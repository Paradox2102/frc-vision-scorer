"""Fresh-capture entry point. Ground truth enters only after trajectory selection."""

import json
import math
import resource
import time
from dataclasses import asdict

from scripts import hindsight as common
from web.field.hindsight import capture, fused, fused_score


def validate(meta, frames, docs):
    if not docs:
        raise ValueError("empty evaluation directory")
    simulated = any(d.get("source", {}).get("kind") == "manta_sim_truth" for d in docs)
    # The standalone clock validator also accepts a minimal timing header.
    if "match" in meta or "roster" in meta:
        roster = meta["roster"]
        if (not docs or len(docs) != len(roster)
                or {str(d.get("team")) for d in docs} != set(roster)):
            raise ValueError("empty or incomplete evaluation roster")
        for doc in docs:
            if (doc.get("match_key") != meta["match"]
                    or doc.get("alliance") != roster[str(doc["team"])]
                    or not doc.get("keyframes")):
                raise ValueError("mismatched or incomplete evaluation document")
            if simulated:
                n = doc.get("video",{}).get("frame_count", 0)
                def valid(i,k):
                    xy=k.get("field_xy")
                    return (k.get("frame")==i and isinstance(xy,(list,tuple)) and len(xy)==2
                            and all(isinstance(v,(int,float)) and math.isfinite(v) for v in xy))
                if (not frames or not isinstance(n,int) or n <= frames[-1]["frame_num"]
                        or doc.get("calibration") != docs[0].get("calibration")
                        or len(doc["keyframes"]) != n
                        or any(not valid(i,k)
                               for i, k in enumerate(doc["keyframes"]))
                        or doc.get("calibration", {}).get("main") != meta["summary"]["calibration_version"]):
                    raise ValueError("incomplete or shifted simulation grid or camera epoch")
    common.validate_source(
        {"frames": frames, "summary": meta["summary"]},
        meta["fps"],
        meta["fingerprint"],
        docs,
        simulated=simulated,
    )
    return "simulation" if simulated else "footage"


def run(args):
    start = time.monotonic()
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)

    def save(name, data):
        common.save(dest / (name + ".json"), data)

    try:
        meta, bundle = capture.load_bundle(args.bundle)
        if not meta.get("match") or not meta.get("roster"):
            raise ValueError("missing match or roster")
        original = common.file_hash(args.bundle / "manifest.json")
        fidelity = capture.verify(meta, bundle)
        save("fidelity", fidelity)
        print("Forward fidelity", fidelity, flush=True)
        summary = meta["summary"]
        timing = summary.get("timings", {})
        if (
            summary.get("reader_failed")
            or not summary.get("window_labels", {}).get("windows")
            or summary.get("window_labels", {}).get("request_errors")
            or summary.get("tracking_backend_used")
            != meta["config"].get("tracking_backend")
            or not summary.get("calibration_version")
            or summary.get("timer_gate_fallback")
            or timing.get("jev.errors")
            or timing.get("jev.quota_errors")
            or not (timing.get("sam3_tracking") or timing.get("sam_views_wall"))
            or not meta["reader"].get("s1")
            and meta["config"]["window_labels_reader"] != "jev"
        ):
            raise ValueError("degraded tracking, calibration or reader")
        config = fused.RevisitFastLinks if args.revisit_fast_links else fused.FusedConfig
        cfg = config(budget_s=args.budget_s)
        chosen = fused.solve(meta, bundle, cfg, args.hide_read)
        elapsed = chosen.pop("solve_s")
        save("solution", chosen)
        # Normalize integer map keys exactly as a consumer of the JSON sees them.
        solution = common.digest(common.load(dest / "solution.json"))
        print("Solved", meta["match"], round(elapsed, 2), chosen["counts"], flush=True)
        if args.repeat:
            repeat = fused.solve(meta, bundle, cfg, args.hide_read)
            repeat.pop("solve_s")
            if common.digest(json.loads(json.dumps(repeat))) != solution:
                raise ValueError("nondeterministic solution")
        docs = common.gt.list_gt(meta["match"], args.gt_dir) if args.gt_dir else common.gt.list_gt(meta["match"])
        source = validate(meta, chosen["arms"]["delivered"]["frames"], docs)
        scores = fused_score.evaluate(meta, bundle, chosen["arms"], docs)
        for key, stats in scores.items():
            save(key, stats.pop("cases"))
        if common.file_hash(args.bundle / "manifest.json") != original:
            raise ValueError("changed manifest")
        save(
            "report",
            {
                "match": meta["match"],
                "source": source,
                "config": asdict(cfg),
                "manifest": original,
                "truth": common.digest(docs),
                "video": meta["video_sha256"],
                "content": common.digest(
                    [
                        bundle["delivered"],
                        [
                            (r["frame"], r["assigned"], [d["pos"] for d in r["dets"]])
                            for r in bundle["update"]
                        ],
                    ]
                ),
                "hidden": args.hide_read,
                "solution": solution,
                "repeated": args.repeat,
                "scores": scores,
                "solve_s": elapsed,
                "total_s": time.monotonic() - start,
                "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "disk": sum(c["size"] for c in meta["chunks"]),
                "fidelity": fidelity,
                "warnings": summary["warnings"],
                "observations": chosen["detections"],
                "rejected": chosen["rejected"],
                "evidence": chosen["counts"],
            },
        )
        print(
            "Paired",
            {k: v["label_correct"] for k, v in scores["full-1.0"]["headlines"].items()},
        )
    except Exception as e:
        save("incomplete", {"error": type(e).__name__, "reason": str(e)})
        raise


def summarize(paths, output):
    """Require two distinct healthy complete captures per venue; don't average a simulation into real footage."""
    from collections import Counter, defaultdict
    from statistics import mean

    groups = defaultdict(list)
    sources = set()
    configs = set()
    manifests = set()
    for path in paths:
        r = common.load(path / "report.json")
        if (
            r["manifest"] in manifests
            or not r["repeated"]
            or r["warnings"]
            or r.get("hidden")
        ):
            raise ValueError("duplicate, unverified, ablated or degraded run")
        sources.add(r["source"])
        manifests.add(r["manifest"])
        groups[r["match"]].append(r)
        configs.add(common.digest(r["config"]))
    if len(configs) != 1 or not groups or len(sources) != 1:
        raise ValueError("incompatible cohorts")
    for group in groups.values():
        if (
            len(group) < 2
            or len({r["truth"] for r in group}) != 1
            or len({r["video"] for r in group}) != 1
            or len({r["content"] for r in group}) != len(group)
        ):
            raise ValueError(
                "insufficient distinct paired repeats or changed video or truth"
            )
    summary = {}
    for key in next(iter(groups.values()))[0]["scores"]:
        arms = {}
        for arm in ("delivered", "forward", "restricted", "free"):
            matches = {}
            total = Counter()
            for m, rs in groups.items():
                scores = [r["scores"][key] for r in rs]
                points = []
                for score in scores:
                    points.append(
                        {
                            **score["headlines"][arm],
                            **{
                                key: sum(
                                    t[arm]["visible"][key]
                                    for t in score["teams"].values()
                                )
                                for key in (
                                    "n_matched",
                                    "n_correct",
                                    "n_wrong",
                                    "n_unlabeled",
                                )
                            },
                        }
                    )
                rates = [100 * h["n_correct"] / h["n_processed"] for h in points]
                counts = Counter()
                for h in points:
                    counts.update(
                        {
                            k: h[k]
                            for k in (
                                "n_processed",
                                "n_correct",
                                "n_wrong",
                                "n_unlabeled",
                            )
                        }
                    )
                    counts.update(
                        missing=h["n_processed"] - h["n_matched"],
                        excluded=h["n"] - h["n_processed"],
                    )
                total.update(counts)
                matches[m] = {
                    "correct_pct": mean(rates),
                    "spread_pp": max(rates) - min(rates),
                    "coverage_pct": 100 * mean(h["coverage"] for h in points),
                    "counts": counts,
                    "switches": sum(s["paths"][arm].get("switches", 0) for s in scores),
                }
            arms[arm] = {
                "matches": matches,
                "counts": total,
                "correct_pct": mean(h["correct_pct"] for h in matches.values()),
                "coverage_pct": mean(h["coverage_pct"] for h in matches.values()),
            }
        base, free = arms["delivered"], arms["free"]
        gain = free["correct_pct"] - base["correct_pct"]
        worst = min(
            free["matches"][m]["correct_pct"] - base["matches"][m]["correct_pct"]
            for m in groups
        )
        spread = max(
            h["spread_pp"] for arm in (base, free) for h in arm["matches"].values()
        )
        episodes = sum(
            len(r["scores"][key]["new_wrong"]) for rs in groups.values() for r in rs
        )
        passed = (
            gain >= 2
            and gain > spread
            and worst >= -1
            and not episodes
            and all(
                free["counts"][k] <= base["counts"][k] for k in ("n_wrong", "missing")
            )
        )
        summary[key] = {
            "arms": arms,
            "gain_pp": gain,
            "max_spread_pp": spread,
            "worst_delta_pp": worst,
            "new_wrong_episodes": episodes,
            "passes": passed,
        }
        print(key, "gain pp", round(gain, 2), "passes", passed)
    common.save(
        output,
        {"source": sources.pop(), "manifests": sorted(manifests), "scores": summary},
    )
