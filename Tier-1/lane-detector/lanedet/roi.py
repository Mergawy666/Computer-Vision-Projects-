"""Step 3: trapezoidal region-of-interest mask."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .config import Config


def roi_polygon(shape: Tuple[int, int], cfg: Config) -> np.ndarray:
    """ROI corners in pixels, int32 array of shape (4, 2)."""
    h, w = shape[:2]
    return np.array([[fx * w, fy * h] for fx, fy in cfg.roi], dtype=np.int32)


def roi_mask(shape: Tuple[int, int], cfg: Config) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [roi_polygon(shape, cfg)], 255)
    return mask


def roi_rows(shape: Tuple[int, int], cfg: Config) -> Tuple[float, float]:
    """(y_bottom, y_top) of the trapezoid - the two rows where lanes are measured."""
    h = shape[0]
    ys = [fy * h for _, fy in cfg.roi]
    return max(ys), min(ys)
