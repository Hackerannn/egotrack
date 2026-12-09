"""Hand-centered image crops shared by Qwen and Grounding DINO."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..schema import HandPose


@dataclass(frozen=True)
class CropROI:
    x: int
    y: int
    width: int
    height: int

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y : self.y + self.height, self.x : self.x + self.width]

    def to_global_bbox(self, bbox: list[float]) -> list[float]:
        x, y, width, height = bbox
        return [x + self.x, y + self.y, width, height]


def hand_rois(
    hands: list[HandPose],
    *,
    image_width: int,
    image_height: int,
    margin: float = 0.75,
    min_size: int = 320,
) -> list[CropROI]:
    """Build one padded square ROI around each valid MediaPipe hand."""
    rois: list[CropROI] = []
    max_size = min(image_width, image_height)
    for hand in hands:
        points = hand.kp2d_array()[:, :2]
        points = points[np.isfinite(points).all(axis=1)]
        if points.size == 0:
            continue
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        center_x = (x0 + x1) / 2
        center_y = (y0 + y1) / 2
        side = max(x1 - x0, y1 - y0, 1.0)
        size = min(max(min_size, math.ceil(side * (1 + 2 * margin))), max_size)
        left = int(round(center_x - size / 2))
        top = int(round(center_y - size / 2))
        left = min(max(left, 0), image_width - size)
        top = min(max(top, 0), image_height - size)
        roi = CropROI(x=left, y=top, width=size, height=size)
        if roi not in rois:
            rois.append(roi)
    return rois
