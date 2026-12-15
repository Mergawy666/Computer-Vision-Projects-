"""Step 4: inverse warping of each photo into its patch of the output canvas."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Projector


@dataclass
class Patch:
    img: np.ndarray     # (h, w, 3) uint8 - photo resampled onto the canvas
    mask: np.ndarray    # (h, w) bool - True where the photo really has pixels
    x0: int             # position of the patch on the canvas
    y0: int

    @property
    def x1(self) -> int:
        return self.x0 + self.img.shape[1]

    @property
    def y1(self) -> int:
        return self.y0 + self.img.shape[0]


def warp_image(img: np.ndarray, proj: Projector, i: int) -> Patch:
    """For each canvas pixel find its source location (inverse map) and sample bilinearly."""
    x0, y0, x1, y1 = proj.bbox(i)
    mx, my, valid = proj.inverse_map(i, x0, y0, x1, y1)
    patch = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0   # drop the ragged 1 px rim
    patch[~mask] = 0
    return Patch(patch, mask, x0, y0)
