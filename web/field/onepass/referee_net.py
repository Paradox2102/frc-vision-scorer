"""Has this official an arm up? Small pictures of a referee in, one number each out.

A foul signal is one arm with the flag held overhead while the other points at the offence. A count is one arm that swings
overhead about once a second. In a single picture both are a raised arm. ``referees`` reads from the seconds around it what it means.

The eye is DINOv2-small as its authors published it (Apache 2.0). Only a straight line through what it sees is trained here. A small
network that copied it found half as many signals, and a match has so few pictures of officials that the big one takes half a second.
"""

from pathlib import Path

import numpy as np
import torch

from web.device import best_device

EYE = "facebook/dinov2-small"
WEIGHTS = Path(__file__).resolve().parents[3] / "models/onepass/referees.pt"
SIZE = 168  # pixels of a picture
ABOVE, AROUND = 0.28, 1.25  # of the picture's side above the head, and the side for a person one high
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def window(box):
    """(left, top, side) of the picture of a person in the box (x0, y0, x1, y1), with room for a raised arm."""
    x0, y0, x1, y1 = box
    wide, tall = x1 - x0, y1 - y0
    side = max(AROUND * min(tall, 2.6 * wide), 2.2 * wide)
    return (x0 + x1) / 2 - side / 2, y0 - ABOVE * side, side


@torch.inference_mode()
def features(eye, pictures, batch=128):
    """[n, 2688] from uint8 BGR pictures [n, SIZE, SIZE, 3]: the whole, and six places above and beside the shoulders."""
    device, kind, out = next(eye.parameters()).device, next(eye.parameters()).dtype, []
    mean, spread = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, SPREAD))
    for i in range(0, len(pictures), batch):
        x = torch.as_tensor(np.ascontiguousarray(pictures[i:i + batch][..., ::-1]), device=device).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, (224, 224), mode="bilinear")
        seen = eye(((x - mean) / spread).to(kind)).last_hidden_state.float()
        places = seen[:, 1:].view(len(x), 16, 16, -1)
        out.append(torch.cat([seen[:, 0]] + [places[:, a:b, c:d].mean((1, 2)) for a, b in ((0, 5), (5, 10)) for c, d in ((0, 5), (5, 11), (11, 16))], 1))
    return torch.cat(out) if out else torch.zeros((0, 2688), device=device)


class Referees:
    def __init__(self, path=WEIGHTS, device=None):
        from transformers import AutoModel

        device = device or best_device()
        self.eye = AutoModel.from_pretrained(EYE).to(device).eval()
        if str(device).startswith("cuda"):
            self.eye = self.eye.half()
        line = torch.load(path, map_location=device, weights_only=True)
        self.mean, self.spread, self.turn, self.shift = (line[k].float() for k in ("mean", "spread", "turn", "shift"))

    def look(self, pictures):
        """[n] how sure an arm is up, for pictures [n, SIZE, SIZE, 3] in any order."""
        return ((features(self.eye, pictures) - self.mean) / self.spread @ self.turn + self.shift).cpu().numpy()
