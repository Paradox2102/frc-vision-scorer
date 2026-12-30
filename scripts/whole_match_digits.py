"""Detached digit pooling after guarded recovery. No pooled reads enter participation."""

from collections import Counter, defaultdict
from math import dist

import numpy as np

from scripts.whole_match_geometry import guarded
from web.field.hindsight.participation import MAX_SPEED, POSITION_TOLERANCE, anchors
from web.field.hindsight.weighted import links
from web.field.hindsight.whole_match import observations


def consensus(samples):
    """Equal frame weights. Columns are [E], 0..9 along each crop's free prefix."""
    if len(samples) < 3 or len({s[0] for s in samples}) != len(samples):
        return None
    n = len(samples[0][1])
    if n < 3 or any(len(s[1]) != n for s in samples):
        return None
    probs = np.stack([s[2][: n + 1] for s in samples])
    avg = probs.mean(axis=0)
    ids = avg.argmax(axis=1)
    if ids[-1] != 0 or 0 in ids[:-1]:
        return None
    number = "".join(str(k - 1) for k in ids[:-1])
    support = probs[:, np.arange(n + 1), ids]
    if (
        support.mean(axis=0).min() < 0.60
        or ((support >= 0.70).sum(axis=0) < 2).any()
        or (support[:, -1] < 0.5).any()
        or any(sum(a != b for a, b in zip(s[1], number)) > 1 for s in samples)
        or ((probs.max(axis=2) >= 0.90) & (probs.argmax(axis=2) != ids)).any()
    ):
        return None
    return number, round(float(support.mean(axis=0).min()), 5)


def permitted(base, team, f):
    return all(
        s["state"] == "moving"
        and not any(
            iv["state"] == "stationary" and iv["start"] <= f <= iv["end"]
            for iv in s["intervals"]
        )
        for s in (
            base["participation"]["teams"][team],
            base["recovery"]["trial_participation"]["teams"][team],
        )
    )


def recover(
    base, meta, trace, roster, fps, projected, packet, tokens, *, decoder=consensus
):
    stats = Counter()
    fn = np.array([f["frame_num"] for f in base["frames"]])
    clock = fn / fps
    periods = np.searchsorted([b for _, b in base["summary"]["processing_ranges"]], fn)
    nodes = []
    offsets = [0]
    for frame, update, f in zip(meta["frames"], trace, fn, strict=True):
        if frame["frame_num"] != f or update["frame"] != f:
            raise ValueError("Grid mismatch")
        nodes.extend(
            observations(
                frame,
                update,
                meta["summary"]["output_center_push"],
                projected.get(f, []),
            )
        )
        offsets.append(len(nodes))
    ix = np.repeat(np.arange(len(fn)), np.diff(offsets))
    before, _ = links(nodes, offsets, clock, periods)
    votes, _, blocked = anchors(nodes, offsets, roster)
    locks = {(v.frame, t): v.node for t, group in votes.items() for v in group}
    eligible = defaultdict(dict)
    claims = defaultdict(set)
    for j, node in enumerate(nodes):
        i = ix[j]
        for r in node.reads:
            raw = packet["reads"][r["ref"]]
            if raw["text"] in roster:
                claims[i, raw["text"]].add(j)
            if r["team"]:
                claims[i, r["team"]].add(j)
            if r["ref"] not in tokens or not node.source.startswith("fused/"):
                continue
            if trace[i]["fused"][int(node.source.split("/")[1])]["color"] != r["color"]:
                continue
            error = dist(node.xy, r["xy"])
            if error > POSITION_TOLERANCE or any(
                k != j and dist(nodes[k].xy, r["xy"]) < error + 0.30
                for k in range(offsets[i], offsets[i + 1])
            ):
                continue
            key = (r["view"], r.get("epoch"))
            if (
                key not in eligible[j]
                or eligible[j][key]["confidence"] < r["confidence"]
            ):
                eligible[j][key] = r
    stats["eligible_nodes"] = len(eligible)
    proposals = defaultdict(dict)

    def veto(j, t):
        i = ix[j]
        node = nodes[j]
        if (
            i in blocked[t]
            or locks.get((i, t), j) != j
            or claims.get((i, t), set()) - {j}
        ):
            return True
        if (
            not node.source.startswith("fused/")
            or not permitted(base, t, fn[i])
            or trace[i]["fused"][int(node.source.split("/")[1])]["color"] != roster[t]
        ):
            return True
        if any(
            r["color"] != roster[t]
            or r["team"] not in (None, t)
            or packet["reads"][r["ref"]]["text"] in roster.keys() - {t}
            for r in node.reads
        ):
            return True
        return any(
            (row["team_number"] == t)
            != (dist(row["field_pos"], node.xy) <= POSITION_TOLERANCE)
            or (row["source"] == node.source and row["team_number"] != t)
            for row in base["frames"][i]["robots"]
        )

    for end, channels in eligible.items():
        for key in channels:
            chain = []
            group = []
            j = end
            while j is not None and clock[ix[end]] - clock[ix[j]] <= 0.8 + 1e-8:
                if not nodes[j].source.startswith("fused/"):
                    break
                chain.append(j)
                r = eligible.get(j, {}).get(key)
                if r:
                    if group:
                        k, last = group[-1]
                        dt = clock[ix[k]] - clock[ix[j]]
                        if (
                            dt > 0.31
                            or dist(last["xy"], r["xy"])
                            > POSITION_TOLERANCE + MAX_SPEED * dt
                        ):
                            break
                    group.append((j, r))
                    if len(group) >= 3 and clock[ix[end]] - clock[ix[j]] >= 0.2 - 1e-8:
                        stats["windows"] += 1
                        choice = decoder([(ix[k], *tokens[q["ref"]]) for k, q in group])
                        if choice and choice[0] in roster:
                            t, score = choice
                            stats["decoded_windows"] += 1
                            if any(veto(k, t) for k in chain):
                                stats["veto_windows"] += 1
                                break
                            exact = sum(tokens[q["ref"]][0] == t for _, q in group)
                            stats[
                                "no_exact_windows"
                                if not exact
                                else "single_exact_windows"
                                if exact == 1
                                else "repeated_exact_windows"
                            ] += 1
                            evidence = {
                                "raw_matches": exact,
                                "frames": [int(fn[ix[k]]) for k, q in reversed(group)],
                                "refs": [q["ref"] for k, q in reversed(group)],
                                "min_mean_probability": score,
                                "view": key[0],
                            }
                            for k, q in group:
                                if len(proposals[k].get(t, {}).get("frames", [])) < len(
                                    group
                                ):
                                    proposals[k][t] = evidence
                j = before.get(j)
    counts = Counter((ix[j], t) for j, teams in proposals.items() for t in teams)
    frames = [{"frame_num": int(f), "robots": []} for f in fn]
    for j, teams in sorted(proposals.items()):
        i = ix[j]
        t = next(iter(teams))
        if len(teams) > 1 or counts[i, t] > 1:
            stats["ambiguous"] += 1
            continue
        ref = teams[t]["refs"][teams[t]["frames"].index(int(fn[i]))]
        if tokens[ref][0] != t:
            stats["nonexact_target"] += 1
        if any(row["team_number"] == t for row in base["frames"][i]["robots"]):
            stats["already_named"] += 1
            continue
        frames[i]["robots"].append(
            {
                "team_number": t,
                "alliance": roster[t],
                "field_pos": list(nodes[j].xy),
                "source": nodes[j].source,
                "state": "visible",
                "direct": False,
                "slot": f"digits/{t}/{fn[i]}",
                "digit_evidence": teams[t],
            }
        )
    trial = dict(
        base, frames=frames, participation=base["recovery"]["trial_participation"]
    )
    result = guarded(base, trial, fps)
    result["digits"] = dict(
        stats,
        added=result["recovery"]["added"],
        rejected=result["recovery"]["rejected"],
    )
    result["digit_candidates"] = [
        dict(row, frame_num=f["frame_num"]) for f in frames for row in f["robots"]
    ]
    result["recovery"] = base["recovery"]
    for t, info in result["participation"]["teams"].items():
        info["digit_measurements"] = info["additional_measurements"]
        info["additional_measurements"] += base["participation"]["teams"][t][
            "additional_measurements"
        ]
    return result


def load_tokens(path, scan, packet):
    with np.load(path, allow_pickle=False) as data:
        if str(data["scan"]) != scan:
            raise ValueError("Different scan")
        refs, texts, probs = (data[k] for k in ("ref", "text", "prob"))
        expected = {
            i
            for i, r in enumerate(packet["reads"])
            if r["confidence"] >= 0.5 and r["color"] in ("red", "blue")
        }
        if (
            set(refs) != expected
            or len(refs) != len(expected)
            or not np.issubdtype(refs.dtype, np.integer)
        ):
            raise ValueError("Invalid references")
        if len(refs) and (
            probs.ndim != 3
            or probs.shape[2] != 11
            or not np.isfinite(probs).all()
            or probs.min() < 0
            or not np.allclose(probs.sum(axis=2), 1, atol=1e-5)
        ):
            raise ValueError("Invalid digit distribution")
        result = {}
        for ref, text, p in zip(refs, texts, probs, strict=True):
            if len(text) >= len(p) or any(ch not in "0123456789" for ch in text):
                raise ValueError("Invalid prefix")
            if text == packet["reads"][ref]["text"]:
                result[int(ref)] = (str(text), p)
        return result, {
            "seconds": float(data["seconds"]),
            "device": str(data["device"]),
            "crops": len(refs),
            "reproduced": len(result),
        }


def run(entry, root, cache, out, appearance=None, projection=False, tight=False):
    import time
    from pathlib import Path

    from scripts import hindsight as h
    from scripts import whole_match as wm
    from scripts import whole_match_batch as batch
    from scripts import whole_match_crops as crops
    from scripts import whole_match_geometry as geo
    from web.field.hindsight import capture

    start = time.monotonic()
    match = entry["match"]
    folder = root / match
    receipt = batch.read(folder / "receipt.json")
    meta, manifest, video, _, uploads, files, pr = batch.inputs(
        entry, batch.source_revision()
    )
    if (
        pr["hashes"] != receipt["inputs"]["hashes"]
        or pr["participation"] != "weighted"
        or pr["extra"]
    ):
        raise ValueError("Different recovery inputs")
    for name in ("crops.json", "combined/paths.json", "base.json"):
        if h.file_hash(folder / name) != receipt["outputs"][name]:
            raise ValueError("Recovery artifacts changed")
    _, bundle = capture.load_bundle(files["capture"].parent)
    trace = wm.captured_trace(manifest, bundle, batch.read(files["job"]), meta, video)
    packet = batch.read(files["reads"])
    wm.validate_native_grid(packet, [x["frame"] for x in trace])
    path = cache / (match + ".npz")
    tokens, report = load_tokens(path, pr["hashes"]["reads"], packet)
    fps = manifest["fps"]
    roster = manifest["roster"]
    revised = meta
    restored = {}
    overlay = Path(entry["panel_epochs"]) if entry.get("panel_epochs") else None
    if (h.file_hash(overlay) if overlay else None) != receipt["inputs"].get(
        "panel_epochs"
    ):
        raise ValueError("Camera overlay mismatch")
    if overlay:
        doc = batch.read(overlay)
        revised = geo.with_epochs(meta, doc, match, manifest["video_sha256"])
        restored = doc["cameras"]
    if appearance:
        with np.load(appearance / (match + ".npz")) as a:
            packed = dict(a)
    else:
        packed = wm.extract(
            trace, video, by_detection=True, main_crop=packet["views"]["main"]
        )
    original = wm.project(match, meta, packet, roster, video, uploads, fps)
    base = wm.solve(meta, trace, roster, fps, packed, original, mode="weighted")
    data = crops.adapted(packet, batch.read(folder / "crops.json"))
    projected = wm.project(match, revised, data, roster, video, uploads, fps)
    projected, _, _ = geo.adjust(meta, trace, projected, data, uploads, match)
    combined = wm.solve(meta, trace, roster, fps, packed, projected, mode="weighted")
    baseline = guarded(base, combined, fps, restored, data)
    if h.digest(baseline) != h.digest(batch.read(folder / "combined/paths.json")):
        raise ValueError("Guarded baseline changed")
    split = time.monotonic()
    result = recover(baseline, meta, trace, roster, fps, projected, packet, tokens)
    report.update(
        baseline_s=split - start,
        aggregation_s=time.monotonic() - split,
        baseline=receipt["outputs"]["combined/paths.json"],
        token_sha256=h.file_hash(path),
        module=h.file_hash(Path(__file__)),
        digits=result["digits"],
    )
    if projection:
        from scripts import whole_match_projection as camera

        start = time.monotonic()
        result = camera.recover(
            result, meta, trace, roster, fps, projected, packet, uploads, match
        )
        report.update(
            projection=result["projection"],
            projection_s=time.monotonic() - start,
            projection_sha256=h.file_hash(Path(camera.__file__)),
        )
    if tight:
        from scripts import whole_match_tight as tighter

        if not projection:
            raise ValueError("Tight reads require the projection baseline")
        h.save(out / match / "reference.json", result)
        start = time.monotonic()
        result = tighter.recover(
            result,
            meta,
            trace,
            roster,
            fps,
            projected,
            packet,
            batch.read(folder / "crops.json"),
        )
        report.update(
            tight=result["tight"],
            tight_s=time.monotonic() - start,
            tight_sha256=h.file_hash(Path(tighter.__file__)),
        )
    h.save(out / match / "paths.json", result)
    h.save(out / match / "receipt.json", report)
    print(match, report, flush=True)


def main():
    import argparse
    import os
    import re
    from pathlib import Path

    from scripts import hindsight as h
    from scripts import whole_match_batch as batch

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    for key in ("baseline", "tokens", "out"):
        parser.add_argument("--" + key, type=h.private, required=True)
    parser.add_argument("--appearance", type=h.private)
    parser.add_argument("--projection", action="store_true")
    parser.add_argument("--tight", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for entry in batch.read(args.plan):
        if not re.fullmatch("[A-Za-z0-9_-]+", entry["match"]):
            raise ValueError("Bad match key")
        run(
            entry,
            args.baseline,
            args.tokens,
            args.out,
            args.appearance,
            args.projection,
            args.tight,
        )


if __name__ == "__main__":
    main()
