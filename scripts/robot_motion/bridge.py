"""Recover only internal gaps between confirmed track observations in a saved replay."""

from copy import deepcopy

import numpy as np
import torch

from . import motion
from .grid import arrays


def window(xy, visible, frames, step, i, t, direction):
    # Edge padding is explicit. Never cross an intervening gap or camera cut.
    ids = i + direction * np.arange(motion.HISTORY)
    valid = (ids >= 0) & (ids < len(xy))
    ids = ids.clip(0, len(xy) - 1)
    valid &= visible[ids, t] & (
        frames[ids] - frames[i] == direction * np.arange(len(ids)) * step
    )
    n = np.logical_and.accumulate(valid).sum()
    if not n:
        raise ValueError("Missing anchor")
    ids[n:] = ids[n - 1]
    return ids, n


def trials(xy, visible, frames, vectors):
    step = np.median(np.diff(frames))
    for team in range(6):
        inds = np.flatnonzero(visible[:, team])
        for k in np.where(np.diff(inds) > 1)[0]:
            i, j = inds[k : k + 2]
            if j - i > motion.MAX_GAP or np.any(np.diff(frames[i : j + 1]) != step):
                continue
            before, n = window(xy, visible, frames, step, i, team, -1)
            for other in range(team // 3 * 3, team // 3 * 3 + 3):
                if not visible[j, other]:
                    continue
                after, m = window(xy, visible, frames, step, j, other, 1)
                pair = np.stack([xy[before, team], xy[after, other]])
                sim = 0.0
                if vectors is not None:
                    f = vectors[before[:n], team].mean(0)
                    g = vectors[after[:m], other].mean(0)
                    sim = float(
                        f @ g / max(np.linalg.norm(f) * np.linalg.norm(g), 1e-6)
                    )
                yield i, j, team, other, pair, sim, min(n, m)


@torch.inference_mode()
def infer(net, xy, visible, frames, vectors=None, *, linker=None):
    groups = list(trials(xy, visible, frames, vectors))
    if not groups:
        return []
    x = torch.tensor(np.stack([r[4] for r in groups]), dtype=torch.float32)
    dt = torch.tensor([(j - i) / 10 for i, j, *_ in groups], dtype=torch.float32)
    _, link, err = net(x, dt, torch.full_like(dt, 0.5))
    best = {}
    similarity = np.array([r[5] for r in groups])
    if linker is None:
        scores = link.numpy() + 4 * similarity
    else:
        # Compare each continuation to both the alternatives and the learned
        # no-return logit (zero). Never use that ranking to rename a path.
        jump = x[:, 1, 0] - x[:, 0, 0]
        v = (x[:, :, 0] - x[:, :, -1]) / 0.5
        residual = jump + (v[:, 1] - v[:, 0]) * dt[:, None] / 2
        features = torch.stack(
            [
                jump.norm(dim=1),
                residual.norm(dim=1),
                torch.as_tensor(similarity, dtype=x.dtype),
                dt,
                link.clamp(-10, 10),
                err,
            ],
            1,
        )
        scores = linker.score(features).flatten().numpy()
    for k, (i, j, team, other, *_) in enumerate(groups):
        if team != other:
            best[i, j, team] = max(best.get((i, j, team), -np.inf), scores[k])
    results = []
    for k, (i, j, t, other, _, _, n) in enumerate(groups):
        if t != other:
            continue
        u = torch.arange(1, j - i) / (j - i)
        pos = net(x[k : k + 1].expand(len(u), -1, -1, -1), dt[k].expand(len(u)), u)[
            0
        ].numpy()
        line = xy[i, t] + u.numpy()[:, None] * (xy[j, t] - xy[i, t])
        competing = best.get((i, j, t), -np.inf)
        if linker is not None:
            competing = max(0.0, competing)
        margin = scores[k] - competing
        results.append(
            (t, i, j, pos, line, float(link[k].sigmoid()), float(err[k]), margin, n)
        )
    return results


def apply(snapshot, grid, results, policy="fill"):
    """A new sidecar only. Measured robot names and locations stay untouched."""
    if policy not in ("linear", "motion", "fill", "adjust"):
        raise ValueError("Unknown gap policy")
    _frames, teams, xy, visible, _ = grid
    out = deepcopy(snapshot)
    taken = xy.copy()
    for t, i, j, pos, line, prob, error, margin, n in sorted(
        results, key=lambda r: -r[5]
    ):
        target = line if policy == "linear" else pos
        if not np.isfinite(target).all():
            raise ValueError("Invalid motion estimate")
        if policy in ("fill", "adjust"):
            if n < 2 or prob < 0.75 or margin < 0.6 or error > 0.52:
                continue
            others = taken[i + 1 : j].copy()
            others[:, t] = np.nan
            if np.any(np.linalg.norm(others - target[:, None], axis=2) < 0.58):
                continue
        for idx, p in enumerate(target, i + 1):
            if visible[idx, t]:
                raise ValueError("Attempted to replace a measurement")
            robots = out["frames"][idx]["robots"]
            original = next(
                (r for r in robots if r.get("team_number") == teams[t]), None
            )
            if original is not None:
                if policy == "fill":
                    continue
                original["original_field_pos"] = original["field_pos"]
                original["field_pos"] = p.tolist()
                original["source"] = "motion_estimate"
            else:
                robots.append(
                    {
                        "team_number": teams[t],
                        "slot": f"gap/{teams[t]}/{i}",
                        "state": "estimated",
                        "field_pos": p.tolist(),
                        "source": "motion_estimate",
                        "alliance": "blue" if t < 3 else "red",
                    }
                )
            taken[idx, t] = p
    return out


def review(snapshot, net, vectors=None, policy="fill"):
    grid = arrays(snapshot)
    frames, _, xy, visible, _ = grid
    fps = snapshot["summary"].get("source_fps")
    if (
        len(frames) < 2
        or frames[0] < 0
        or np.any(np.diff(frames) <= 0)
        or not fps
        or not np.isfinite(fps)
        or abs(fps / np.median(np.diff(frames)) - 10) > 0.05
    ):
        raise ValueError("Expected ordered 10 Hz paths with source fps")
    clock = inference_clock(snapshot, frames)
    return apply(snapshot, grid, infer(net, xy, visible, clock, vectors), policy)


def inference_clock(snapshot, frames):
    # Adjacent processing ranges can have consecutive frame numbers. Give the
    # inference clock an explicit break so neither history can span the cut.
    clock = frames
    ranges = snapshot["summary"].get("processing_ranges", [])
    if len(ranges) > 1:
        period = np.searchsorted([end for _, end in ranges], frames)
        clock = frames + period
    return clock


def refine_snapshot(snapshot, net, mode="learned"):
    """Keep observed coordinates separately when generating a corrected position."""
    from scipy.ndimage import gaussian_filter1d

    from .refine import predict

    out = deepcopy(snapshot)
    frames, teams, xy, visible, _ = arrays(snapshot)
    if mode == "gaussian":
        delta = np.zeros_like(xy)
        for t in range(6):
            ix = np.flatnonzero(np.isfinite(xy[:, t, 0]))
            for group in np.split(
                ix, np.where(np.diff(frames[ix]) != np.median(np.diff(frames)))[0] + 1
            ):
                if len(group) >= 6:
                    delta[group, t] = (
                        gaussian_filter1d(xy[group, t], 1.0, axis=0) - xy[group, t]
                    )
        risk = np.zeros(visible.shape)
    else:
        delta, risk = predict(net, xy, visible, inference_clock(snapshot, frames))
    if mode == "protected":
        # Preserve geometry in contested areas. Moving a track near another
        # robot can change which team gets the closest measurement.
        from scipy.ndimage import minimum_filter1d

        pair = np.linalg.norm(xy[:, :, None] - xy[:, None, :], axis=-1)
        pair[:, np.arange(6), np.arange(6)] = np.inf
        room = minimum_filter1d(
            np.where(np.isfinite(pair), pair, np.inf).min(2), size=7, axis=0
        )
        scale = np.clip((room - 1.25) / 0.75, 0, 1)
        norm = np.linalg.norm(delta, axis=-1)
        scale *= np.minimum(1.0, 0.35 / np.maximum(0.001, norm))
        delta *= scale[:, :, None]
    for i, f in enumerate(out["frames"]):
        for r in f["robots"]:
            if not r.get("team_number"):
                continue
            j = teams.index(r["team_number"])
            if mode == "high_risk" and risk[i, j] < 0.8:
                continue
            if mode == "coasts" and visible[i, j]:
                continue
            r["original_field_pos"] = r["field_pos"]
            r["field_pos"] = (xy[i, j] + delta[i, j]).tolist()
            if mode != "gaussian":
                r["position_risk"] = float(risk[i, j])
    return out
