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
    """Sub-pixel rim fit; a weak fit is retried on the outermost edge.

    On bright, worn coins (silver on white paper) the inner bead ring or the portrait can be a
    stronger edge than the rim itself. Such fits give themselves away by few agreeing rays or a
    large residual, so only those are repeated - good fits are left exactly as they are.
    """
    c = _refine(gray_smooth, cx, cy, r, cfg, outermost=False)
    if c is None or (c.support >= cfg.weak_rim_support and c.rms <= cfg.weak_rim_rms * c.r):
        return c
    o = _refine(gray_smooth, c.x, c.y, c.r, cfg, outermost=True)
    if o is None or not c.r <= o.r <= 1.12 * c.r:
        return c
    more_rays = o.support > c.support + 0.05
    much_tighter = o.rms < 0.5 * c.rms and o.support >= cfg.weak_rim_support
    return o if more_rays or much_tighter else c       # the retry has to earn it


def _refine(gray_smooth: np.ndarray, cx: float, cy: float, r: float, cfg: Config, outermost: bool) -> Optional[Circle]:
    """Find the rim along ``refine_angles`` rays and fit a circle (two passes, three for the outermost edge)."""
    h, w = gray_smooth.shape
    n = cfg.refine_angles
    src = gray_smooth
    if outermost:                      # faint edges drown in 8-bit rounding: work on a float copy of the neighbourhood
        src = cv2.GaussianBlur(gray_smooth.astype(np.float32), (0, 0), 0.8)
    floor = cfg.faint_edge if outermost else 2.0
    for _ in range(3 if outermost else 2):
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        rad = np.arange(0.82 * r, 1.22 * r, 0.25)
        xs = cx + np.outer(np.cos(ang), rad)
        ys = cy + np.outer(np.sin(ang), rad)
        inside = (xs >= 1) & (xs < w - 2) & (ys >= 1) & (ys < h - 2)
        prof = cv2.remap(src, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
        grad = np.abs(np.gradient(prof.astype(np.float32), axis=1))
        grad[~inside] = 0
        k = grad.argmax(axis=1)
        if outermost:
            strong = grad >= np.maximum(cfg.outer_edge_frac * grad.max(axis=1, keepdims=True), floor)
            last = strong.shape[1] - 1 - strong[:, ::-1].argmax(axis=1)
            for i in np.flatnonzero(strong.any(axis=1)):
                j = last[i]
                while j > 0 and grad[i, j - 1] > grad[i, j]:      # climb to the top of that edge
                    j -= 1
                k[i] = j
        strength = grad[np.arange(n), k]
        # the rim of a bright coin fades on the lit side, so the retry accepts fainter rays too
        ok = strength > (0.99 * floor if outermost else max(floor, 0.35 * np.percentile(strength, 90)))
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
