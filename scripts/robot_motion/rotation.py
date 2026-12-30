"""Interpolation inside a gap with two already-observed heading histories."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from scripts.heading.decoder import error, smooth

from . import motion
from .association import write


def raw_angles(path):
    """Read per-frame evidence only, before temporal heading inference."""
    from scripts.heading.wireframe_refine import fuse

    views = []
    for name in ["first", "second"]:
        with np.load(path / f"{name}.npz") as z:
            views.append(z["moments"] * z["quality"][..., None])
    return fuse(views, np.ones(views[0].shape[:-1]))


def masked_decode(cues, gap):
    """Decode each side independently. No heading observation from inside the gap."""
    n = len(cues)
    h = motion.HISTORY
    angles, _ = smooth(cues.reshape(n * 2, h, 3).transpose(1, 0, 2))
    joined = np.zeros((h * 2 + gap - 1, n, 3), dtype=cues.dtype)
    joined[:h] = cues[:, 0, ::-1].transpose(1, 0, 2)
    joined[-h:] = cues[:, 1].transpose(1, 0, 2)
    interpolated, _ = smooth(joined)
    return angles.T.reshape(n, 2, h), interpolated[h - 1 + gap // 2]


def real(root, raw=False):
    heading = Path("scripts/heading")
    # Angles are field yaw in radians. Labels are relative to the local camera.
    for match in ["qm8", "sf13m1", "f1m1"]:
        if match == "qm8":
            path = root / "cur8/v3"
            with np.load(path / "samples.npz") as a:
                bearing = a["bearing"]
            theta = np.load(path / "decoded.npz")["angles"]
            with (heading / "turn_checks.csv").open() as f:
                checks = [
                    (int(r["team"]), int(r["frame30"]), float(r["view_degrees"]))
                    for r in csv.DictReader(f)
                ]
        else:
            path = root / "holdout/recovery" / match
            bearing = np.load(root / "holdout" / match / "dense.npz")["bearing"]
            theta = np.load(path / "decoded.npz")["yaw"]
            with (heading / "holdout_checks.csv").open() as f:
                checks = [
                    (int(r["team"]), 30 * int(r["seconds"]), float(r["view_degrees"]))
                    for r in csv.DictReader(f)
                    if r["match"] == match
                ]
        with np.load(path / "bumper-poses.npz") as a:
            directed = a["directed"]
            roster = list(a["teams"])
        idx = np.array([r[1] for r in checks])
        j = np.array([roster.index(r[0]) for r in checks])
        truth = np.deg2rad([r[2] for r in checks]) + bearing[idx, j, 0]
        if raw:
            theta = raw_angles(path if match == "qm8" else root / "holdout" / match)
            directed = np.abs(theta[:, :, 0]) > 0
        yield match, theta, directed, idx, j, truth, 3


def simulated(root):
    for p in sorted(root.glob("*.npz")):
        with np.load(p) as d:
            if str(d["split"]) != "val":
                continue
            theta = d["state"][:, :, 2]
        idx, j = np.indices(theta[::5].shape).reshape(2, -1)
        idx = idx * 5
        yield p.stem, theta, np.ones_like(theta, bool), idx, j, theta[idx, j], 1


@torch.inference_mode()
def evaluate(net, source, data):
    for key, theta, available, idx, j, truth, stride in data:
        for gap in [6, 10, 20]:
            lags = stride * (np.arange(motion.HISTORY) + gap // 2)
            ix = (
                idx[:, None, None]
                + lags[None, None, :] * np.array([-1, 1])[None, :, None]
            )
            valid = ((ix >= 0) & (ix < len(theta))).all(axis=(1, 2))
            ix = ix.clip(0, len(theta) - 1)
            valid &= available[ix, j[:, None, None]].all(axis=(1, 2))
            if not valid.any():
                continue
            values = theta[ix, j[:, None, None]][valid]
            controls = []
            if theta.ndim == 3:
                values, baseline = masked_decode(values, gap)
                controls.append(("smoother", baseline))
            angle = torch.tensor(values, dtype=torch.float32)
            n = len(angle)
            start, end = angle[:, :, 0].numpy().T
            mid = start + 0.5 * np.angle(np.exp(1j * (end - start)))
            pred = net.direction(
                angle, torch.full((n,), gap / 10.0), torch.full((n,), 0.5)
            ).numpy()
            for name, val in (
                ("last", start),
                ("shortest", mid),
                ("trained", pred),
                *controls,
            ):
                err = np.degrees(error(val, truth[valid]))
                if not np.isfinite(err).all():
                    raise ValueError("Invalid angular reference")
                yield {
                    "match": key,
                    "source": source,
                    "gap_s": gap / 10,
                    "method": name,
                    "checks": n,
                    "within15": int((err <= 15).sum()),
                    "wrong_side": int((err >= 45).sum()),
                    "mean_deg": round(float(err.mean()), 3),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--headings", type=Path, default=Path(".parallax-dev/heading"))
    a = p.parse_args()
    net = motion.load(a.root / "models/motion.pt")
    rows = [
        *evaluate(net, "sim", simulated(a.root / "sets")),
        *evaluate(net, "broadcast", real(a.headings)),
        *evaluate(net, "masked", real(a.headings, raw=True)),
    ]
    write(a.out, rows)
    for source in ("sim", "broadcast", "masked"):
        for gap in (0.6, 1.0, 2.0):
            for name in (
                ("shortest", "trained", "smoother")
                if source == "masked"
                else ("shortest", "trained")
            ):
                group = [
                    r
                    for r in rows
                    if r["source"] == source
                    and r["gap_s"] == gap
                    and r["method"] == name
                ]
                n = sum(r["checks"] for r in group)
                print(
                    source,
                    gap,
                    name,
                    n,
                    sum(r["within15"] for r in group),
                    sum(r["wrong_side"] for r in group),
                    round(
                        sum(r["mean_deg"] * r["checks"] for r in group) / max(n, 1), 2
                    ),
                )
