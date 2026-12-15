"""Remove the black, curved borders left by warping."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def largest_inner_rectangle(mask: np.ndarray, max_side: int = 700) -> Tuple[int, int, int, int]:
    """Largest axis-aligned rectangle containing only True pixels -> (x0, y0, x1, y1).

    Classic 'maximal rectangle in a binary matrix': keep a histogram of column
    heights row by row and use a stack to find the best rectangle per row.
    Runs on a down-scaled mask, then scales the answer back.
    """
    h, w = mask.shape
    k = max(1, int(np.ceil(max(h, w) / max_side)))
    small = cv2.resize(mask.astype(np.uint8), (max(w // k, 1), max(h // k, 1)), interpolation=cv2.INTER_AREA) >= 1
    sh, sw = small.shape
    heights = np.zeros(sw, int)
    best, best_rect = 0, (0, 0, 1, 1)
    for r in range(sh):
        heights = np.where(small[r], heights + 1, 0)
        stack = []                                              # (start_col, height)
        for c in range(sw + 1):
            cur = heights[c] if c < sw else 0
            start = c
            while stack and stack[-1][1] >= cur:
                s, hh = stack.pop()
                area = hh * (c - s)
                if area > best:
                    best, best_rect = area, (s, r - hh + 1, c, r + 1)
                start = s
            stack.append((start, cur))
    x0, y0, x1, y1 = (v * k for v in best_rect)
    return x0, y0, min(x1, w), min(y1, h)


def crop(pano: np.ndarray, mask: np.ndarray, mode: str):
    """Return (cropped panorama, (x0, y0, x1, y1))."""
    h, w = mask.shape
    if mode == "none" or not mask.any():
        return pano, (0, 0, w, h)
    if mode == "bbox":
        ys, xs = np.where(mask)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    elif mode == "inner":
        box = largest_inner_rectangle(mask)
        m = 2                                                    # small safety margin against the rim
        if box[2] - box[0] > 4 * m and box[3] - box[1] > 4 * m:
            box = (box[0] + m, box[1] + m, box[2] - m, box[3] - m)
    else:
        raise ValueError("crop must be 'inner', 'bbox' or 'none'")
    return pano[box[1]:box[3], box[0]:box[2]], box
