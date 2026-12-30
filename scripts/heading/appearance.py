"""Local team appearance models for replay headings. No network or gallery lookup."""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from web.field.match_order import match_sort_key

ROOT = Path(__file__).resolve().parents[2] / "data" / "orientation"
MATCH = re.compile(
    r"([0-9]{4}[a-z0-9]+)_(?:qm[1-9][0-9]*|(?:ef|qf|sf|f)[1-9][0-9]*m[1-9][0-9]*)"
)
SEEDS = (1, 2, 3)


def eligible(match, sources):
    target = MATCH.fullmatch(match or "")
    if not target or not sources:
        return False
    # A shared encoder has seen *every* source in the pack. Never filter just
    # one team's head and accidentally use a future match through the backbone.
    for source in sources:
        earlier = MATCH.fullmatch(source)
        if (
            not earlier
            or earlier[1] != target[1]
            or match_sort_key(source) >= match_sort_key(match)
        ):
            return False
    return True


def select_pack(match, root=ROOT):
    target = MATCH.fullmatch(match or "")
    if not target:
        return None
    choices = []
    for path in sorted((root / target[1]).glob("*/manifest.json")):
        try:
            info = json.loads(path.read_text())
            teams, sources = info["teams"], info["sources"]
            if (
                not eligible(match, sources)
                or not teams
                or len(teams) != len(set(teams))
            ):
                continue
            if not all((path.parent / f"curie-{i}.npz").is_file() for i in SEEDS):
                continue
            choices.append((path.parent, teams, sources))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return max(choices, key=lambda p: max(map(match_sort_key, p[2])), default=None)


def load_models(directory, count, device):
    import torch

    from .curie_fit import create

    models = []
    for seed in SEEDS:
        model = create(count)
        with np.load(directory / f"curie-{seed}.npz", allow_pickle=False) as state:
            model.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
        models.append(model.to(device).eval())
    return models


def predict_tiles(models, tiles, heads, bearing):
    """First, second and fourth circular moments in the field frame, and quality."""
    import torch

    from .train import ORDERS, inputs

    pred = []
    with torch.inference_mode():
        for model in models:
            device = next(model.parameters()).device
            batches = []
            for batch in torch.from_numpy(tiles).split(256):
                x = inputs(batch.to(device), False)
                y = model(x).reshape(len(x), -1, 7)
                flip = model(x.flip(3)).reshape_as(y)
                # The reflected camera angle is pi - theta.
                flip *= x.new_tensor([-1, 1, 1, -1, 1, -1, 1])
                out = 0.5 * (y + flip)
                out[:, :, 6] = out[:, :, 6].sigmoid()
                batches.append(out.cpu().numpy())
            pred.append(np.concatenate(batches)[np.arange(len(heads)), heads])
    avg = np.mean(pred, 0)
    moments = (avg[:, 0:6:2] + 1j * avg[:, 1:6:2]) * np.exp(
        1j * bearing[:, None] * ORDERS
    )
    return moments, avg[:, 6]


def install(directory, event, teams, root=ROOT):
    """Install a curie_fit ensemble and its full training provenance, without crops."""
    with np.load(directory / "views.npz", allow_pickle=False) as views:
        sources = sorted(
            {f"{event}_{key}" for key in views["match"]}, key=match_sort_key
        )
        if set(views["team"]) != set(range(len(teams))):
            raise ValueError("Team list must match every trained head in index order")
    if (
        not sources
        or not all(MATCH.fullmatch(key) for key in sources)
        or not re.fullmatch("[0-9]{4}[a-z0-9]+", event)
        or len(set(teams)) != len(teams)
        or not all(t.isdigit() for t in teams)
    ):
        raise ValueError("Invalid event, match identifiers or team list")
    dest = root / event / sources[-1]
    dest.mkdir(parents=True, exist_ok=False)
    try:
        for seed in SEEDS:
            shutil.copyfile(directory / f"curie-{seed}.npz", dest / f"curie-{seed}.npz")
        (dest / "manifest.json").write_text(
            json.dumps({"sources": sources, "teams": teams}) + "\n"
        )
    except BaseException:
        shutil.rmtree(dest)
        raise
    return dest


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("event")
    parser.add_argument("teams", nargs="+")
    args = parser.parse_args()
    print(install(args.directory, args.event, args.teams))
