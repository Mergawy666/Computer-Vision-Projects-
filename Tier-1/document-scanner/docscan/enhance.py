"""Turn a rectified colour crop into a clean 'scanned' look."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from . import config

MODES = ("color", "gray", "bw")


def remove_shadows(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven lighting by dividing out the estimated background."""
    k = max(15, (min(gray.shape[:2]) // 30) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.medianBlur(bg, k if k % 2 else k + 1)
    return cv2.divide(gray, bg, scale=255)


def remove_specks(bw: np.ndarray, min_frac: float) -> np.ndarray:
    """Whiten isolated black blobs smaller than ``min_frac`` of the page area."""
    min_area = min_frac * bw.size
    if min_area <= 1:
        return bw
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(bw), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < min_area
    small[0] = False  # label 0 is the paper
    out = bw.copy()
    out[small[labels]] = 255
    return out


def enhance(image: np.ndarray, mode: str = "bw", block_size: Optional[int] = None,
            c: Optional[int] = None) -> np.ndarray:
    """Apply a scan style.

    color : keep colours, flatten lighting on the luminance channel
    gray  : shadow-free grayscale
    bw    : shadow-free + adaptive Gaussian threshold (classic scanner look)
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    if mode == "color":
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = remove_shadows(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = remove_shadows(gray)
    if mode == "gray":
        return gray

    short = min(gray.shape[:2])
    if block_size is None:
        block_size = max(3, int(config.ADAPTIVE_BLOCK_FRAC * short))
    blur = max(3, int(config.PRE_BLUR_FRAC * short) | 1)
    c = config.ADAPTIVE_C if c is None else c
    block_size = block_size if block_size % 2 else block_size + 1
    bw = cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray, (blur, blur), 0), 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c,
    )
    return remove_specks(bw, config.MIN_SPECK_FRAC)
