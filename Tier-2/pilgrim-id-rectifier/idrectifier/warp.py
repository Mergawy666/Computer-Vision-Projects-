"""Perspective rectification (homography + warpPerspective)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .geometry import order_points

# Long-side / short-side ratios for common targets.
ASPECT_PRESETS = {"id": 85.6 / 53.98, "badge": 4 / 3, "passport": 125 / 88}


def resolve_aspect(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    key = value.lower()
    if key in ASPECT_PRESETS:
        return ASPECT_PRESETS[key]
    ratio = float(value)
    if ratio < 1:
        ratio = 1 / ratio
    return ratio


def four_point_transform(image: np.ndarray, corners: np.ndarray, aspect: Optional[float] = None,
                         fill=(0, 0, 0)) -> np.ndarray:
    """Warp the quadrilateral ``corners`` of ``image`` into a flat rectangle.

    The output size is taken from the longest opposite edges. If ``aspect``
    (long/short side ratio) is given, the height is forced to match it while
    keeping the detected orientation (portrait vs landscape). ``fill`` is the
    colour used where the quadrilateral leaves the photo.
    """
    tl, tr, br, bl = order_points(corners)
    width = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    height = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    width, height = max(width, 1), max(height, 1)

    if aspect:
        if width >= height:
            height = int(round(width / aspect))
        else:
            height = int(round(width * aspect))

    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    H = cv2.getPerspectiveTransform(order_points(corners), dst)
    return cv2.warpPerspective(image, H, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=tuple(float(v) for v in fill))
