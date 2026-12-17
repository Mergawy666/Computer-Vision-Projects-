"""Fallback for real luggage tags that have no complete four-sided outline.

The quad detector needs four visible sides. An airline tag looped around a
handle often lacks that: its ends leave the photo, or the paper bends away.
It still contains a straight, bright panel with two long sides, so here the
paper is segmented, a line is fitted to each long side, and the two ends are
cut square to them. That gives four corners for the usual homography.

Corners may lie slightly outside the photo. Nothing is invented there: the
missing area is filled with plain paper colour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from . import config
from .warp import four_point_transform

SEG_SIDE = 600  # segmentation runs on a copy with this long side


@dataclass
class Strip:
    corners: np.ndarray   # (4, 2) TL, TR, BR, BL; may lie slightly outside the photo
    fill: float           # overlap between the fitted outline and the segmented paper
    mask: np.ndarray      # full-size uint8 mask: 255 = paper inside the outline


def _masks(small: np.ndarray) -> List[np.ndarray]:
    """Several guesses at 'paper'; the fitted shape decides which one is right.

    Bright in any colour (tags have coloured stripes), and white only, each at
    two brightness levels. The second level separates white paper from other
    bright things it touches, such as a metal bench.
    """
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    value = cv2.GaussianBlur(hsv[:, :, 2], (0, 0), 1.0)
    white = hsv[:, :, 1] < config.STRIP_WHITE_SATURATION
    level, _ = cv2.threshold(value, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    high, _ = cv2.threshold(value[value > level].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU) \
        if (value > level).any() else (level, None)
    return [(m & (value > v)).astype(np.uint8) * 255 for v in (level, high) for m in (np.ones_like(white), white)]


def _solid_parts(mask: np.ndarray) -> List[np.ndarray]:
    """Largest blobs with print and barcodes filled in, and thin bridges removed."""
    n = max(mask.shape)
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, n // 70) | 1,) * 2)
    open_ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, n // 40) | 1,) * 2)
    pad = n // 20  # closing must not stick to the image border
    m = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, close), cv2.MORPH_OPEN, open_)
    m = m[pad:-pad, pad:-pad]
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    parts = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(c) >= config.STRIP_MIN_AREA * mask.size:
            parts.append(cv2.drawContours(np.zeros_like(mask), [c], -1, 255, cv2.FILLED))
    return parts


def _fit_side(t, s):
    """Line fit s = a*t + b that drops outliers (torn corners, watermarks)."""
    keep = np.ones(len(t), bool)
    for _ in range(5):
        coef = np.polyfit(t[keep], s[keep], 1)
        res = np.abs(np.polyval(coef, t) - s)
        keep = res <= max(1.5, 2.5 * float(np.median(res)))
    return coef


def _fit_quad(part: np.ndarray, angle: float) -> Optional[np.ndarray]:
    """Four corners around one blob, or None if it has no two long sides.

    ``angle`` is only the first guess (degrees) for the direction of the sides.
    """
    H, W = part.shape
    ys, xs = np.nonzero(part)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    centre = pts.mean(axis=0).astype(np.float64)
    along = np.array([-np.sin(np.radians(angle)), np.cos(np.radians(angle))])

    for _ in range(4):  # each pass starts from the axis of the sides just fitted
        across = np.array([along[1], -along[0]])
        rel = pts - centre
        s, t = rel @ across, np.round(rel @ along).astype(int)
        t0, rows = t.min(), np.arange(t.max() - t.min() + 1) + t.min()
        left, right = np.full(len(rows), np.inf), np.full(len(rows), -np.inf)
        np.minimum.at(left, t - t0, s)
        np.maximum.at(right, t - t0, s)
        count = np.bincount(t - t0, minlength=len(rows))
        width = float(np.percentile(count, 75))
        full = np.nonzero(count >= 0.5 * width)[0]  # thinner rows belong to a slanted cut

        def on_paper_edge(side):  # rows that end at the paper's side, not at a cut or the photo border
            ok = (count >= 0.85 * width) & np.isfinite(side)
            p = centre + np.where(ok, side, 0)[:, None] * across + rows[:, None] * along
            return ok & (p[:, 0] > 2) & (p[:, 0] < W - 3) & (p[:, 1] > 2) & (p[:, 1] < H - 3)

        vl, vr = on_paper_edge(left), on_paper_edge(right)
        if len(full) < config.STRIP_MIN_LENGTH * width or min(vl.sum(), vr.sum()) < 0.3 * len(full):
            return None
        fl, fr = _fit_side(rows[vl], left[vl]), _fit_side(rows[vr], right[vr])
        sides, ends = (fl, fr), rows[[full[0], full[-1]]]
        quad = np.array([centre + np.polyval(sides[i], ends[j]) * across + ends[j] * along
                         for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))], np.float32)
        along = along + (fl[0] + fr[0]) / 2 * across
        along /= np.linalg.norm(along)
    return quad if cv2.isContourConvex(quad) else None


def find_strip(image: np.ndarray) -> Optional[Strip]:
    """Find the best paper strip in the photo, or None."""
    H, W = image.shape[:2]
    scale = min(1.0, SEG_SIDE / max(H, W))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    best, best_score = None, 0.0
    for mask in _masks(small):
        for part in _solid_parts(mask):
            for angle in range(-75, 90, 30):
                quad = _fit_quad(part, angle)
                if quad is None:
                    continue
                shape = cv2.fillPoly(np.zeros_like(part), [np.round(quad).astype(np.int32)], 255)
                fill = np.count_nonzero(shape & part) / max(np.count_nonzero(shape | part), 1)
                score = fill ** 2 * np.sqrt(np.count_nonzero(part))
                if fill >= config.STRIP_MIN_FILL and score > best_score:
                    hull = cv2.convexHull(np.argwhere(part)[:, ::-1].astype(np.int32))
                    paper = cv2.fillPoly(np.zeros_like(part), [hull], 255) & shape
                    best_score = score
                    best = Strip(((quad + 0.5) / scale - 0.5).astype("float32"), fill, cv2.resize(paper, (W, H)))
    return best


def flatten_strip(image: np.ndarray, strip: Strip, aspect: Optional[float] = None) -> np.ndarray:
    """Rectify the strip; anything that is not paper becomes plain paper colour."""
    paper = np.median(image[strip.mask > 200], axis=0)
    clean = image.copy()
    clean[strip.mask < 128] = paper
    return four_point_transform(clean, strip.corners, aspect, fill=paper)
