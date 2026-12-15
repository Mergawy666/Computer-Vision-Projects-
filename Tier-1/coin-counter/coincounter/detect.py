"""Circle detection: Gaussian blur -> HoughCircles -> sub-pixel radius refinement.

HoughCircles finds *where* the coins are; its radius is only good to a pixel or
two, which is not enough to tell a 21 mm coin from a 23 mm one. So every
candidate is refined by looking along rays from its centre for the rim edge and
fitting a circle through those edge points.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import Config


@dataclass
class Circle:
    x: float
    y: float
    r: float                 # radius in pixels (refined)
    support: float = 1.0     # fraction of rays that found a consistent rim edge
    rms: float = 0.0         # rim-fit residual (px)


def hough_circles(gray: np.ndarray, r_min: float, r_max: float, cfg: Config) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (0, 0), cfg.blur_sigma)
    # Canny's upper threshold follows the photo's contrast, so dim photos still produce edges
    contrast = float(np.percentile(blur, 99) - np.percentile(blur, 1))
    param1 = cfg.hough_param1 * float(np.clip(contrast / 200.0, 0.25, 1.5))
    found = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=cfg.hough_dp,
                             minDist=max(5.0, cfg.min_dist_factor * r_min),
                             param1=param1, param2=cfg.hough_param2,
                             minRadius=int(max(3, r_min)), maxRadius=int(np.ceil(r_max)))
    return np.zeros((0, 3), np.float32) if found is None else found[0].astype(np.float32)


def _fit_circle(pts: np.ndarray) -> Tuple[float, float, float]:
    """Algebraic (Kasa) least-squares circle through points."""
    A = np.c_[2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))]
    b = (pts ** 2).sum(axis=1)
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(cx), float(cy), float(np.sqrt(max(c + cx * cx + cy * cy, 1e-9)))


def refine(gray_smooth: np.ndarray, cx: float, cy: float, r: float, cfg: Config) -> Optional[Circle]:
    """Find the rim along ``refine_angles`` rays and fit a circle (two passes)."""
    h, w = gray_smooth.shape
    n = cfg.refine_angles
    for _ in range(2):
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rad = np.arange(0.82 * r, 1.22 * r, 0.25)
        xs = cx + np.outer(np.cos(ang), rad)
        ys = cy + np.outer(np.sin(ang), rad)
        inside = (xs >= 1) & (xs < w - 2) & (ys >= 1) & (ys < h - 2)
        prof = cv2.remap(gray_smooth, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
        grad = np.abs(np.gradient(prof.astype(np.float32), axis=1))
        grad[~inside] = 0
        k = grad.argmax(axis=1)
        strength = grad[np.arange(n), k]
        ok = strength > max(2.0, 0.35 * np.percentile(strength, 90))
        if ok.sum() < 12:
            return None
        pts = np.c_[xs[np.arange(n), k], ys[np.arange(n), k]][ok]
        px, py, pr = _fit_circle(pts)
        res = np.abs(np.hypot(pts[:, 0] - px, pts[:, 1] - py) - pr)
        keep = res < max(1.5, 2.5 * np.median(res))
        if keep.sum() >= 12:
            px, py, pr = _fit_circle(pts[keep])
            res = np.abs(np.hypot(pts[keep, 0] - px, pts[keep, 1] - py) - pr)
            support = keep.sum() / n
        else:
            support = ok.sum() / n
        if abs(pr - r) > 0.3 * r:
            return None
        cx, cy, r = px, py, pr
    return Circle(cx, cy, r, float(support), float(np.sqrt((res ** 2).mean())))


def non_max_suppress(circles: List[Circle]) -> List[Circle]:
    """Drop duplicates: a circle whose centre lies inside a better-supported one."""
    out: List[Circle] = []
    for c in sorted(circles, key=lambda c: (-c.support, c.rms)):
        if all(np.hypot(c.x - o.x, c.y - o.y) > 0.6 * min(c.r, o.r) for o in out):
            out.append(c)
    return out


def detect_circles(gray: np.ndarray, r_min: float, r_max: float, cfg: Config,
                   exclude: Optional[np.ndarray] = None) -> List[Circle]:
    cand = hough_circles(gray, r_min, r_max, cfg)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.0)
    circles: List[Circle] = []
    for x, y, r in cand:
        if exclude is not None and exclude[int(np.clip(y, 0, exclude.shape[0] - 1)), int(np.clip(x, 0, exclude.shape[1] - 1))]:
            continue
        c = refine(smooth, float(x), float(y), float(r), cfg)
        if c is not None and c.support >= cfg.min_edge_support:
            circles.append(c)
    return non_max_suppress(circles)
