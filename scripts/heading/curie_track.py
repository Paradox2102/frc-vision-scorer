"""Compare single and multiple camera estimates on a shared set of Curie QM8 views."""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .curie import ROOT, TEAM
from .curie_refs import annotations


def predict(data, model_dir, *, destination=None, roster=TEAM, heads=TEAM):
    import torch

    from .curie_fit import create
    from .predict import infer
    from .train import ORDERS, inputs

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    valid, bearing = data["valid"], data["bearing"]
    crops = data["images"][valid]
    tiles = np.stack(
        [cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA) for x in crops]
    )
    teams = np.array([heads.index(t) for t in roster])[np.nonzero(valid)[1]]
    pred = []
    with torch.inference_mode():
        for seed in (1, 2, 3):
            model = create(len(heads))
            with np.load(model_dir / f"curie-{seed}.npz", allow_pickle=False) as state:
                model.load_state_dict(
                    {k: torch.from_numpy(state[k]) for k in state.files}
                )
            model.to(device).eval()

            def forward(batch, model=model):
                x = inputs(batch.to(device), False)
                y = model(x).reshape(-1, len(heads), 7)
                flip = model(x.flip(3)).reshape_as(y)
                # The reflected camera angle is pi - theta.
                flip *= x.new_tensor([-1, 1, 1, -1, 1, -1, 1])
                out = 0.5 * (y + flip)
                out[:, :, 6] = out[:, :, 6].sigmoid()
                return out.cpu().numpy()

            values = np.concatenate(
                [forward(batch) for batch in torch.from_numpy(tiles).split(256)]
            )
            pred.append(values[np.arange(len(teams)), teams])
    avg = np.mean(pred, 0)
    moments = np.zeros((*valid.shape, 3), np.complex64)
    moments[valid] = (avg[:, 0:6:2] + 1j * avg[:, 1:6:2]) * np.exp(
        1j * bearing[valid, None] * ORDERS
    )
    quality = np.zeros(valid.shape, np.float32)
    quality[valid] = avg[:, 6]
    if destination is not None:
        np.savez(destination, moments=moments, quality=quality)
        return
    sim = infer(
        tiles,
        bearing[valid],
        np.ones(len(tiles), bool),
        ROOT.parent / "rgb-41.npz",
        False,
        device,
    )
    baseline = np.zeros_like(moments)
    baseline[valid] = sim
    np.savez(
        model_dir / "estimates.npz", moments=moments, quality=quality, baseline=baseline
    )


def corner_support(data):
    """Require bumper evidence near this track to use a corner camera."""
    root = Path(".parallax-dev/hindsight/unseen-dec20/corners")
    frames = {f: i for i, f in enumerate(data["frames"])}
    scale, uv = data["scale"], data["uv"]
    support = np.zeros_like(scale)
    for det in json.loads((root / "2026cur_qm8.low.json").read_bytes()):
        if det["frame"] not in frames:
            continue
        i = frames[det["frame"]]
        v = 1 if det["view"] == "corner_left" else 2
        x, y, x2, y2 = det["box"]
        center = [0.5 * (x + x2) + 960 * (v - 1), 0.5 * (y + y2) + 703]
        for j, t in enumerate(TEAM):
            if det["color"] != ("blue" if j < 2 else "red"):
                continue
            matched = det["team"] == str(t)
            if not matched and det["team"]:
                continue
            dx, dy = (center - uv[i, j, v]) / max(scale[i, j, v], 1)
            if abs(dx) < (0.68 if matched else 0.42) and -0.1 < dy < 0.65:
                support[i, j, v] = max(support[i, j, v], 1 if matched else 0.65)
    support[:, :, 0] = 1
    return support


def follow(vectors):
    """Causal at 10 Hz given fixed weights and positions. Coast for up to 0.5 s."""
    estimates = np.full(vectors.shape[:2], np.nan)
    source = np.zeros_like(estimates, dtype=np.uint8)
    for j in range(vectors.shape[1]):
        state = 0j
        age = 6
        for i, views in enumerate(vectors[:, j]):
            # Squared strengths favour the view with clearer direction.
            strength = np.abs(views)
            weight = np.where(strength >= 0.17, strength, 0.0)
            z = np.sum(views * weight) / max(0.001, weight.sum())
            if abs(z) >= 0.30:
                if age > 5:
                    state = z
                else:
                    state = 0.55 * state + 0.45 * z
                age = 0
                if abs(state) > 0.16:
                    estimates[i, j] = np.angle(state)
                    source[i, j] = 1 + np.argmax(strength)
            else:
                state *= 0.84
                age += 1
                if age <= 5 and abs(state) > 0.14:
                    estimates[i, j] = np.angle(state)
                    source[i, j] = 4
    return estimates, source


def score(data, heading):
    byframe = {f: i for i, f in enumerate(data["frames"])}
    bearing = data["bearing"]
    rows = []
    for q, f, j, c, a, role in annotations():
        if role != "check":
            continue
        i = byframe[f]
        truth = a + bearing[i, j, c]
        err = abs(np.rad2deg(np.angle(np.exp(1j * (heading[i, j] - truth)))))
        rows.append([i, j, err])
    return np.array(rows)


def summarize(rows):
    err = rows[:, 2]
    return {
        "n": len(err),
        "reports": int(np.isfinite(err).sum()),
        "correct": int((err < 45).sum()),
        "quarter": int(((err >= 45) & (err < 135)).sum()),
        "opposite": int((err >= 135).sum()),
        "median_deg": round(float(np.nanmedian(err)), 1),
    }


def main():
    os.umask(0o077)
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent
    data = np.load(ROOT / "q8.npz")
    predict(data, directory)
    raw = np.load(directory / "estimates.npz")
    support = corner_support(data)
    z = raw["moments"][..., 0] * raw["quality"] * support
    report = {}
    for name, obs in (
        ("sim_main", raw["baseline"][..., :1, 0]),
        ("main", z[..., :1]),
        ("combined", z),
    ):
        yaw, source = follow(obs)
        rows = score(data, yaw)
        report[name] = dict(
            **summarize(rows), sources=np.bincount(source.ravel(), minlength=5).tolist()
        )
        print(name, report[name])
        np.savez(
            directory / (name + ".npz"),
            yaw=yaw,
            source=source,
            checks=rows,
            strength=np.abs(obs),
        )
    for j, t in enumerate(TEAM):
        report[t] = summarize(rows[rows[:, 1] == j])
        print(t, report[t], np.bincount(source[:, j], minlength=5))
    (directory / "checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
