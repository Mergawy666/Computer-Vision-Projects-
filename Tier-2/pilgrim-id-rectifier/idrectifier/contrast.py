"""Shading correction and local contrast enhancement (CLAHE in LAB)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from . import config
from .whitebalance import linear_to_srgb, srgb_to_linear


def clahe_lab(image: np.ndarray, clip_limit: Optional[float] = None,
              tiles: Optional[int] = None) -> np.ndarray:
    """Equalise lightness tile by tile; leave the colour channels alone.

    Working on L (not on B, G, R) stretches contrast without shifting hue. The
    tiles are kept roughly square, so a tall luggage tag and a wide ID card are
    treated alike. ``clip_limit=0`` returns the image unchanged.
    """
    clip_limit = config.CLAHE_CLIP_LIMIT if clip_limit is None else clip_limit
    if clip_limit <= 0:  # OpenCV itself would read 0 as "no limit at all"
        return image.copy()
    tiles = tiles or config.CLAHE_TILES
    h, w = image.shape[:2]
    short = min(h, w)
    grid = (max(1, round(tiles * w / short)), max(1, round(tiles * h / short)))  # (cols, rows)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=grid)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def estimate_light(image: np.ndarray) -> np.ndarray:
    """Estimate the light reaching each point of the card (linear, B G R, float32).

    1. A morphological closing per channel removes thin dark print, so what is
       left is the colour of the local background.
    2. A coloured header or stripe is background too, but it is dark because of
       its INK, not because of shade. Such areas differ from paper in colour
       far more than shade does, so they are masked out.
    3. Masked areas borrow the light of the nearest paper pixel.

    Returned at the resolution of ``image``, scaled so fully lit paper is 1.
    """
    h, w = image.shape[:2]
    scale = min(1.0, 320.0 / min(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    k = max(5, int(config.SHADING_KERNEL_FRAC * min(small.shape[:2])) | 1)
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    paper = srgb_to_linear(cv2.medianBlur(paper, k)) + 1e-3

    # colour as two log ratios: unchanged by brightness, only slightly by shade
    chroma = np.stack([np.log(paper[:, :, 0] / paper[:, :, 1]), np.log(paper[:, :, 2] / paper[:, :, 1])], axis=2)
    bright = paper.sum(axis=2)
    typical = np.median(chroma[bright >= np.median(bright)], axis=0)
    is_paper = np.linalg.norm(chroma - typical, axis=2) < config.SHADING_MAX_CHROMA
    if is_paper.mean() < 0.2:  # strongly coloured card: no safe choice, use everything
        is_paper[:] = True

    holes = np.where(is_paper, 0, 255).astype(np.uint8)
    holes = cv2.dilate(holes, np.ones((5, 5), np.uint8))  # drop mixed pixels at the border
    if (holes == 0).any():
        _, labels = cv2.distanceTransformWithLabels(holes, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        source = np.zeros((labels.max() + 1, 3), np.float32)
        source[labels[holes == 0]] = paper[holes == 0]
        paper = source[labels]
    paper = cv2.GaussianBlur(paper, (0, 0), k / 3.0)
    full = np.percentile(paper, 95, axis=(0, 1)).astype(np.float32)  # keeps the paper's own tint
    return cv2.resize(paper / full, (w, h), interpolation=cv2.INTER_LINEAR)


def flatten_shading(image: np.ndarray) -> np.ndarray:
    """Cancel sun / shade differences: ``reflectance = photo / light``.

    Done per channel in linear light, so it also removes the blue tint of the
    shade, which one global white balance cannot do.
    """
    light = np.maximum(estimate_light(image), config.SHADING_MIN_LIGHT)
    return linear_to_srgb(srgb_to_linear(image) / light)
