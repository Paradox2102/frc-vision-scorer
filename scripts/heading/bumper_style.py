"""Bumper projection, local alignment and drawing shared by previews and match renders."""

import cv2
import numpy as np

DARK = (27, 19, 12)
GOLD = (53, 228, 255)
WHITE = (248, 249, 246)
STYLES = ("Outline", "Brackets", "Glass", "Wireframe", "Corner pins")


def project(cal, xy, angle, width=0.86, *, length=None):
    """Corner zero and one span the intake. Project upper, middle and lower rings."""
    ang = np.atleast_1d(angle)
    f = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
    l = np.stack([-f[:, 1], f[:, 0]], axis=-1)
    # Support a distinct fore-aft length and side-to-side width per sample.
    f *= np.asarray(width if length is None else length).reshape(-1, 1)
    l *= np.asarray(width).reshape(-1, 1)
    square = xy + 0.5 * np.stack([f + l, f - l, -f - l, -f + l], axis=1)
    pts = np.empty((len(ang), 3, 4, 3))
    pts[..., :2] = square[:, None]
    pts[..., 2] = np.array([0.21, 0.13, 0.05])[:, None]
    uv, ok = cal.project_checked(pts.reshape(-1, 3), margin_px=None)
    if not ok.all():
        raise ValueError("robot outside projection")
    return uv.reshape(len(ang), 3, 4, 2)


def registration(tile, ring, red, *, open_intake=None, with_quality=False):
    """Find a small pose correction from nearby visible bumper fabric.

    For a clockwise square in field coordinates, the edges running left in
    the main view are nearest the camera. 6497 has an open intake face.
    """
    b, g, r = cv2.split(np.float32(tile))
    if red:
        ink = np.minimum((r - g - 12) / 30, (r - b - 12) / 30) * np.clip(
            (b - 0.38 * g - 3) / 16, 0, 1
        )
    else:
        ink = (b - np.maximum(r, g) - 10) / 34
    ink = np.clip(ink, 0, 1)
    mask = cv2.GaussianBlur(ink, (9, 9), 2)
    # Search in screen space so small position errors don't change the side.
    dy, dx = np.mgrid[-30:31:3, -48:49:3]
    delta = np.stack([dx.ravel(), dy.ravel()], -1)
    mid = ring[:, 1]
    vec = np.roll(mid, -1, axis=1) - mid
    weights = np.maximum(0, -vec[:, :, 0])
    if open_intake is None:
        open_intake = red  # The red preview robot is 6497.
    if open_intake:
        weights[:, 0] = 0
    points = mid[:, :, None] + np.linspace(0.06, 0.94, 13)[:, None] * vec[:, :, None]
    xy = points[:, None] + delta[:, None, None]
    samples = cv2.remap(
        mask,
        np.float32(xy.reshape(len(ring) * len(delta), -1, 2)),
        None,
        cv2.INTER_LINEAR,
    )
    mean = samples.reshape(len(ring), len(delta), 4, 13).mean(-1)
    mass = weights.sum(1)[:, None]
    scores = (mean * weights[:, None]).sum(-1) / np.maximum(45, mass)
    scores -= 0.14 * ((delta / [34, 24]) ** 2).sum(-1)
    scores -= 0.16 * np.linspace(-1, 1, len(ring))[:, None] ** 2
    k, m = np.unravel_index(np.argmax(scores), scores.shape)
    correction = np.r_[delta[m], k - (len(ring) // 2)]
    if with_quality:
        return correction, float(scores[k, m])
    return correction


def draw(tile, rings, style, red, *, directed=True):
    """Use the same fitted bumper corners for all five treatments."""
    image = tile.copy()
    accent = (121, 107, 255) if red else (255, 182, 89)
    top, p, bottom = rings

    def path(points, col, width, loop=False):
        q = np.int32(np.rint(np.array(points) * 16))
        cv2.polylines(image, [q], loop, col, width, cv2.LINE_AA, shift=4)

    def line(points, col, width, loop=False):
        path(points, DARK, width + 2, loop)
        path(points, col, width, loop)

    def fill(points, col, alpha):
        q = np.int32(np.rint(np.array(points) * 16))
        overlay = image.copy()
        cv2.fillConvexPoly(overlay, q, col, cv2.LINE_AA, shift=4)
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, dst=image)

    def section(a, b, lo, hi):
        return [a + lo * (b - a), a + hi * (b - a)]

    if style == 0:
        line(p, WHITE, 2, True)
        line(p[:2], GOLD, 4)
    elif style == 1:
        for j, pt in enumerate(p):
            prev = p[j - 1]
            nxt = p[(j + 1) % 4]
            corner = [pt + 0.22 * (prev - pt), pt, pt + 0.22 * (nxt - pt)]
            line(corner, GOLD if directed and j < 2 else WHITE, 3)
        if not directed:
            return image
        tip = (p[0] + p[1]) / 2
        line(
            [
                p[0] * 0.6 + p[1] * 0.4,
                tip + 0.16 * (tip - (p[2] + p[3]) / 2),
                p[0] * 0.4 + p[1] * 0.6,
            ],
            GOLD,
            3,
        )
    elif style == 2:
        fill(p, accent, 0.36)
        line(p, accent, 2, True)
        forward = 0.77 * p[:2] + 0.23 * p[3:1:-1]
        tongue = [
            *section(p[0], p[1], 0.30, 0.70),
            *section(forward[1], forward[0], 0.37, 0.63),
        ]
        fill(tongue, GOLD, 0.98)
        path(tongue, DARK, 1, True)
    elif style == 3:
        # Only draw the near walls so the far side doesn't obscure the chassis.
        for j in range(4):
            k = (j + 1) % 4
            if top[k, 0] > top[j, 0]:
                continue
            face = [top[j], top[k], bottom[k], bottom[j]]
            fill(face, accent, 0.22)
            line(face[1:] + face[:1], accent, 1)
        line(top, WHITE, 2, True)
        if directed:
            line(top[:2], GOLD, 4)
    elif style == 4:
        # Small screen-space squares mark each physical corner.
        ghost = image.copy()
        path(p, WHITE, 1, True)
        cv2.addWeighted(image, 0.56, ghost, 0.44, 0, dst=image)
        for j, pt in enumerate(p):
            corners = pt + [[-5, -5], [5, -5], [5, 5], [-5, 5]]
            fill(corners, GOLD if directed and j < 2 else WHITE, 1.0)
            path(corners, DARK, 2, True)
    return image
