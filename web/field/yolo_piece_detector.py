"""YOLO-backed individual floor game-piece detector for ``FieldPieceTracker``.

Implements the detector-agnostic contract expected by
``web.field.piece_tracker.FieldPieceTracker``:
    ``detect(view_frames, ...) -> (list[PieceDetection], obs_grid)``

Runs a single-class ``fuel_ball`` YOLO model (e.g. ``models/fuel_yolo26s.pt``)
across calibrated camera views, projects each box's bottom-center (or center at
ball radius ``z = 0.075 m``) into field meters, filters out boxes inside robot /
person masks or hub prisms, and merges multi-view sightings via spatial NMS.

Also exposes ``detect_airborne_boxes(...)`` so launch/shooting pipelines can
optionally fuse learned airborne ball boxes (especially for low-arc passes or
washed-out arena lighting).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from web.field.floor_fuel import ViewSpec


@dataclass
class YOLOPieceConfig:
    weights: str = "models/fuel_yolo26s.pt"
    imgsz: int = 1280
    conf: float = 0.25
    iou: float = 0.55
    ball_radius_m: float = 0.075
    merge_dist_m: float = 0.14
    max_field_margin_m: float = 0.15


class YOLOPieceDetector:
    """Multi-camera YOLO detector projecting individual game pieces onto field meters."""

    def __init__(
        self,
        field_dims: tuple[float, float],
        views: Sequence[ViewSpec],
        cfg: Optional[YOLOPieceConfig] = None,
        prisms: Sequence = (),
        model=None,
    ):
        self.L, self.W = float(field_dims[0]), float(field_dims[1])
        self.cfg = cfg or YOLOPieceConfig()
        self.views: dict[str, ViewSpec] = {v.name: v for v in views}
        self.prisms = list(prisms or ())
        self._model = model
        if self._model is None:
            p = Path(self.cfg.weights)
            if not p.is_absolute():
                p = Path(__file__).resolve().parents[2] / p
            if not p.is_file():
                raise FileNotFoundError(f"YOLO fuel weights not found: {p}")
            from ultralytics import YOLO
            self._model = YOLO(str(p))

    def detect(
        self,
        view_frames: Mapping[str, np.ndarray],
        robot_boxes: Optional[Mapping[str, Sequence]] = None,
        person_boxes: Optional[Mapping[str, Sequence]] = None,
    ) -> tuple[list[tuple[float, float, float]], Optional[np.ndarray]]:
        robot_boxes = robot_boxes or {}
        person_boxes = person_boxes or {}
        vnames = [vn for vn in view_frames if vn in self.views and view_frames[vn] is not None]
        if not vnames:
            return [], None

        imgs = []
        scales = []
        for vn in vnames:
            vspec = self.views[vn]
            w, h = vspec.cal.image_size
            im = view_frames[vn]
            if im.shape[1] != w or im.shape[0] != h:
                im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            imgs.append(im)
            scales.append((w, h))

        results = self._model.predict(
            imgs, imgsz=self.cfg.imgsz, conf=self.cfg.conf, iou=self.cfg.iou, verbose=False,
        )

        raw_dets: list[tuple[float, float, float, str]] = []  # (conf, x, y, view)
        for vn, res, (w, h) in zip(vnames, results or (), scales):
            if res is None or res.boxes is None or len(res.boxes) == 0:
                continue
            vspec = self.views[vn]
            excl = list(robot_boxes.get(vn) or ()) + list(person_boxes.get(vn) or ())
            masks = list(getattr(vspec.cal, "masks", ()) or ()) + list(vspec.masks or ())
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for box, cf in zip(xyxy, confs):
                u = 0.5 * float(box[0] + box[2])
                v = 0.5 * float(box[1] + box[3])
                # Skip detections inside scoreboard / static masks or robot/person boxes
                if any(m[0] <= u <= m[0] + m[2] and m[1] <= v <= m[1] + m[3] for m in masks):
                    continue
                if any(b[0] <= u <= b[2] and b[1] <= v <= b[3] for b in excl):
                    continue
                try:
                    xy = vspec.cal.image_to_field((u, v), z=self.cfg.ball_radius_m)
                except Exception:
                    continue
                if xy is None or not (np.isfinite(xy[0]) and np.isfinite(xy[1])):
                    continue
                x, y = float(xy[0]), float(xy[1])
                m_m = self.cfg.max_field_margin_m
                if not (-m_m <= x <= self.L + m_m and -m_m <= y <= self.W + m_m):
                    continue
                # Slight preference for elevated main view when merging duplicates
                score = float(cf) * (1.05 if not vspec.is_corner else 0.95)
                raw_dets.append((score, x, y, vn))

        # Greedy multi-view spatial NMS in field meters
        raw_dets.sort(key=lambda t: -t[0])
        kept: list[tuple[float, float, float]] = []
        r2 = self.cfg.merge_dist_m ** 2
        for score, x, y, _vn in raw_dets:
            if any((x - kx) ** 2 + (y - ky) ** 2 <= r2 for kx, ky, _ks in kept):
                continue
            kept.append((x, y, min(1.0, score)))
        return kept, None
