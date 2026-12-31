"""Is this robot off the floor, hanging on a cage? One picture of a robot in the climb panel of 2025 in, one number out."""

import cv2
import numpy as np
import torch
from torch import nn

from web.device import best_device

WEIGHTS = "models/onepass/hang.pt"
SIZE = (144, 176)  # width, height


def crop(panel, box):
    """The robot with some air above for the cage and some floor below for the gap."""
    x0, y0, x1, y1 = box
    side = max((x1 - x0) * 1.25, (y1 - y0) * 1.55 * SIZE[0] / SIZE[1], 24)
    tall = side * SIZE[1] / SIZE[0]
    cx, bottom = (x0 + x1) / 2, y1 + 0.18 * tall
    a, b = np.float32([[cx - side / 2, bottom - tall], [cx + side / 2, bottom - tall], [cx - side / 2, bottom]]), np.float32([[0, 0], [SIZE[0], 0], [0, SIZE[1]]])
    return cv2.warpAffine(panel, cv2.getAffineTransform(a, b), SIZE, flags=cv2.INTER_AREA if side > SIZE[0] else cv2.INTER_LINEAR, borderValue=(114, 114, 114))


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(inplace=True))


class Mix(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.way = nn.Sequential(block(a, b, 2), block(b, b), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return nn.functional.silu(self.way(x) + self.skip(x))


class HangNet(nn.Module):
    """Keeps where in the picture something is: the gap under the bumper is always at the same height of the crop."""

    def __init__(self, wide=32):
        super().__init__()
        self.body = nn.Sequential(block(3, wide, 2), Mix(wide, wide * 2), Mix(wide * 2, wide * 4), Mix(wide * 4, wide * 6))
        self.head = nn.Sequential(nn.Conv2d(wide * 6, 32, 1), nn.SiLU(inplace=True), nn.Flatten(), nn.Dropout(0.4), nn.Linear(32 * 11 * 9, 96), nn.SiLU(inplace=True),
                                  nn.Dropout(0.4), nn.Linear(96, 1))

    def forward(self, x):
        return self.head(self.body(x))[:, 0]


def load(path=WEIGHTS, device=None):
    device = device or best_device()
    net = HangNet()
    net.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
    return net.to(device).eval()


@torch.inference_mode()
def look(net, crops, batch=256):
    """[n] logits for BGR crops [n, 176, 144, 3]."""
    out = []
    for i in range(0, len(crops), batch):
        x = torch.as_tensor(crops[i:i + batch], device=next(net.parameters()).device).permute(0, 3, 1, 2).float() / 255 - 0.45
        out.append(net(x * 4).float().cpu())
    return torch.cat(out).numpy() if out else torch.zeros(0).numpy()
