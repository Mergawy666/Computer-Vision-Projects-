"""Steps 4-5: HoughLinesP, slope-based left/right separation, line fitting.

Every rule here is a plain geometric test, so each decision can be explained.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

from .config import Config

EMPTY = np.zeros((0, 4), dtype=np.float32)


def hough_segments(edges: np.ndarray, cfg: Config) -> np.ndarray:
    """Probabilistic Hough transform -> (N, 4) array of x1, y1, x2, y2."""
    h = edges.shape[0]
    segs = cv2.HoughLinesP(
        edges, 1, np.pi / 180, cfg.hough_threshold,
        minLineLength=max(5, int(cfg.min_line_len_frac * h)),
        maxLineGap=max(2, int(cfg.max_line_gap_frac * h)),
    )
    return EMPTY if segs is None else segs.reshape(-1, 4).astype(np.float32)


def paint_response(blurred: np.ndarray, cfg: Config) -> np.ndarray:
    """White top-hat: keeps bright features narrower than the kernel (paint stripes)
    and removes large-scale brightness steps (road edges, shadows, kerbs)."""
    k = max(7, int(cfg.paint_kernel_frac * blurred.shape[1]) | 1)
    th = cv2.morphologyEx(blurred, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return cv2.dilate(th, np.ones((5, 5), np.uint8))      # tolerate a few pixels of misalignment


def keep_painted(segs: np.ndarray, tophat: np.ndarray, cfg: Config, samples: int = 8) -> np.ndarray:
    """Drop Hough segments that do not run along a bright stripe."""
    if len(segs) == 0:
        return segs
    t = np.linspace(0.0, 1.0, samples)[None, :]
    xs = np.clip((segs[:, [0]] + (segs[:, [2]] - segs[:, [0]]) * t).astype(int), 0, tophat.shape[1] - 1)
    ys = np.clip((segs[:, [1]] + (segs[:, [3]] - segs[:, [1]]) * t).astype(int), 0, tophat.shape[0] - 1)
    contrast = tophat[ys, xs].mean(axis=1)
    # absolute floor + relative test: real paint is clearly "stripier" than edges of
    # shadows / road borders, whatever the overall light level (day or night)
    floor = max(cfg.paint_contrast, cfg.paint_relative * float(contrast.max()))
    return segs[contrast >= floor]


def segment_slopes(segs: np.ndarray) -> np.ndarray:
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dx == 0, np.inf, dy / dx)


def split_left_right(segs: np.ndarray, width: int, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """Slope rule (image y points down):

    * left lane marking  -> slope NEGATIVE, lies in the left part of the image
    * right lane marking -> slope POSITIVE, lies in the right part
    * near-horizontal / near-vertical segments are discarded
    """
    if len(segs) == 0:
        return EMPTY, EMPTY
    s = segment_slopes(segs)
    a = np.abs(s)
    ok = (a >= cfg.min_abs_slope) & (a <= cfg.max_abs_slope)
    xmax = np.maximum(segs[:, 0], segs[:, 2])
    xmin = np.minimum(segs[:, 0], segs[:, 2])
    left = ok & (s < 0) & (xmax < cfg.side_limit * width)
    right = ok & (s > 0) & (xmin > (1 - cfg.side_limit) * width)
    return segs[left], segs[right]


def _x_at(segs: np.ndarray, y: float) -> np.ndarray:
    """Where each segment, extended to infinity, crosses row ``y``."""
    s = segment_slopes(segs)
    return segs[:, 0] + (y - segs[:, 1]) / s


def _lengths(segs: np.ndarray) -> np.ndarray:
    return np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])


def select_line(segs: np.ndarray, y_ref: float, width: int, cfg: Config) -> np.ndarray:
    """Choose the group of segments that forms the ego-lane marking.

    All segments are extrapolated to the bottom row and grouped by where they
    land (a length-weighted histogram, peaks taken one by one). Then:

    1. groups with less than ``inner_ratio`` of the strongest group's evidence are ignored
       (noise, shadows, short dashes of far-away lanes);
    2. of the remaining groups the one NEAREST the image centre wins -
       the ego lane is bounded by the innermost markings, not by the road
       edge or a guard-rail further out.
    """
    if len(segs) <= 1:
        return segs
    x = _x_at(segs, y_ref)
    w = _lengths(segs)
    bin_w = max(2.0, cfg.cluster_frac * width)
    remaining = np.ones(len(segs), bool)
    groups = []                                   # (centre_x, evidence, member indices)
    for _ in range(5):
        if not remaining.any():
            break
        idx_all = np.flatnonzero(remaining)
        xs, ws = x[idx_all], w[idx_all]
        bins = np.clip(np.floor((xs + width) / bin_w).astype(int), 0, int(3 * width / bin_w) + 1)
        hist = np.bincount(bins, weights=ws, minlength=bins.max() + 3)
        smooth = hist + np.roll(hist, 1) + np.roll(hist, -1)
        peak = int(np.argmax(smooth))
        near = np.abs(bins - peak) <= 1
        centre = np.average(xs[near], weights=ws[near])
        members = np.abs(xs - centre) <= cfg.cluster_tol_frac * width
        groups.append((centre, float(ws[members].sum()), idx_all[members]))
        remaining[idx_all[members]] = False
    best = max(g[1] for g in groups)
    eligible = [g for g in groups if g[1] >= cfg.inner_ratio * best]
    chosen = min(eligible, key=lambda g: abs(g[0] - width / 2.0))
    return segs[chosen[2]]


def fit_lane(segs: np.ndarray, y_bottom: float, y_top: float, width: int,
             cfg: Config) -> Tuple[Optional[np.ndarray], float]:
    """Length-weighted least-squares line  x = m*y + b  through all end points.

    Returns ``(np.array([x_at_bottom, x_at_top]), evidence)`` where evidence is
    the total segment length in pixels, or ``(None, 0)`` if there is too little.
    """
    if len(segs) == 0:
        return None, 0.0
    h_ref = y_bottom  # ~ frame height
    evidence = float(_lengths(segs).sum())
    if evidence < cfg.min_evidence_frac * h_ref:
        return None, 0.0

    ys = np.concatenate([segs[:, 1], segs[:, 3]])
    xs = np.concatenate([segs[:, 0], segs[:, 2]])
    wt = np.concatenate([_lengths(segs), _lengths(segs)])
    if np.ptp(ys) < 5:
        return None, 0.0

    m, b = np.polyfit(ys, xs, 1, w=wt)
    resid = np.abs(xs - (m * ys + b))
    good = resid < 0.02 * width
    if 4 <= good.sum() < len(xs) and np.ptp(ys[good]) >= 5:   # one robust refit
        m, b = np.polyfit(ys[good], xs[good], 1, w=wt[good])
    return np.array([m * y_bottom + b, m * y_top + b], dtype=np.float32), evidence


def plausible_pair(left: Optional[np.ndarray], right: Optional[np.ndarray], width: int, cfg: Config) -> bool:
    """Is the lane width at the bottom row believable?"""
    if left is None or right is None:
        return True
    gap = right[0] - left[0]
    return cfg.min_lane_width_frac * width <= gap <= cfg.max_lane_width_frac * width
