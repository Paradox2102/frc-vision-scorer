"""Retrieve poses by visual similarity to the annotated team-specific views."""

import os

import cv2
import numpy as np

from .curie import ROOT
from .curie_track import corner_support
from .refine_refs import DEST


def extract(data=None, *, folder=DEST, active=None, references=DEST):
    import torch
    from torch.nn import functional as F
    from transformers import AutoModel

    if data is None:
        data = np.load(ROOT / "q8.npz")
    bank = np.load(references / "views.npz")
    if active is None:
        active = data["valid"] & (corner_support(data) > 0)
    tiles = np.stack(
        [
            cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
            for im in data["images"][active]
        ]
    )
    samples = np.concatenate([bank["tiles"], tiles])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    model = (
        AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True)
        .eval()
        .to(device)
    )
    dtype = torch.float16 if device == "cuda" else torch.float32
    model.to(dtype=dtype)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    with torch.inference_mode():
        for block in torch.from_numpy(samples).split(192):
            x = block.to(device).permute(0, 3, 1, 2).flip(1) / 255.0
            x = F.interpolate(
                (x - mean) / std, size=(140, 140), mode="bilinear", align_corners=False
            )
            enc = model(pixel_values=x.to(dtype)).last_hidden_state.float()
            patches = (
                F.normalize(enc[:, 1:], dim=-1)
                .transpose(1, 2)
                .reshape(len(x), -1, 10, 10)
            )
            # Keep spatial information: the same hopper on the left or right must differ.
            pooled = F.adaptive_avg_pool2d(patches[:, :, 1:9, 1:9], (4, 4)).flatten(1)
            desc = torch.cat([F.normalize(pooled), 0.5 * F.normalize(enc[:, 0])], dim=1)
            feats.append(desc)
        refs, query = torch.cat(feats).split([len(bank["tiles"]), len(tiles)])
        sims = np.zeros((len(query), len(refs)), np.float32)
        selfsim = np.zeros((len(refs), len(refs)), np.float32)
        for j in range(active.shape[1]):
            ri = np.flatnonzero(bank["team"] == j)
            qi = np.flatnonzero(np.nonzero(active)[1] == j)
            center = refs[ri].mean(0)
            ref = F.normalize(refs[ri] - center)
            sims[np.ix_(qi, ri)] = (
                (F.normalize(query[qi] - center) @ ref.T).cpu().numpy()
            )
            selfsim[np.ix_(ri, ri)] = (ref @ ref.T).cpu().numpy()
        np.savez(folder / "similarities.npz", sim=sims, selfsim=selfsim, active=active)
    print(len(samples), device)


def estimate(data=None, *, folder=DEST, references=DEST):
    bank = np.load(references / "views.npz")
    if data is None:
        data = np.load(ROOT / "q8.npz")
    match = np.load(folder / "similarities.npz")
    active = match["active"]
    sim, rr = match["sim"], match["selfsim"]
    harmonics = np.array([1, 2, 4])
    target = np.exp(1j * bank["angle"][:, None] * harmonics) * bank["quality"][:, None]
    pred = np.zeros((*active.shape, 3), complex)
    q = np.zeros((len(sim), 3), complex)
    for j in range(active.shape[1]):
        idx = np.flatnonzero(bank["team"] == j)
        qi = np.flatnonzero(np.nonzero(active)[1] == j)
        train = rr[np.ix_(idx, idx)]
        test = sim[np.ix_(qi, idx)]
        # Regularized similarities allow conflicting or unusable views to cancel.
        coef = np.linalg.solve(train + 0.22 * np.eye(len(idx)), target[idx])
        q[qi] = test @ coef
    pred[active] = q * np.exp(1j * data["bearing"][active, None] * harmonics)
    return pred


if __name__ == "__main__":
    os.umask(0o077)
    extract()
    np.savez(DEST / "matches.npz", moments=estimate())
