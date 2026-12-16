"""Card corner detection that survives a hard shadow lying across the card.

The Tier 1 scanner (docscan) took the largest 4-sided contour. In harsh sun
that fails: the shadow border is itself a strong edge, so it merges with the
outline or cuts the card into two smaller "cards". Here several detectors only
PROPOSE quads, and one score decides between them:

* ``contour_candidates`` - Canny edges -> contours -> 4-point polygons
* ``hough_candidates``   - every sensible set of four Hough lines, intersected

A real card has edge pixels under all four of its sides, and it is larger than
the pieces a shadow cuts from it. ``score_quads`` rewards exactly that.

Detection works on a downscaled copy and returns corners in the coordinates of
the ORIGINAL image, ordered TL, TR, BR, BL.
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import config
from .geometry import line_intersection, order_points, polygon_area
from .whitebalance import srgb_to_linear

SIDE_SAMPLES = 60   # points checked along each side of a candidate
CORNER_SKIP = 0.10  # ignore this share at both ends of a side (rounded corners)


def _downscale(image: np.ndarray, work_height: Optional[int] = None):
    work_height = work_height or config.WORK_HEIGHT
    h = image.shape[0]
    scale = work_height / float(h) if h > work_height else 1.0
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else image.copy()
    return small, scale


def _log_encode(small: np.ndarray) -> np.ndarray:
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    k = config.LOG_STRENGTH
    lin = srgb_to_linear(np.arange(256, dtype=np.uint8))
    lut = np.round(255 * np.log1p(k * lin) / np.log1p(k)).astype(np.uint8)
    return cv2.LUT(cv2.GaussianBlur(small, (0, 0), config.BLUR_SIGMA), lut)


def compute_edges(small: np.ndarray) -> np.ndarray:
    """Canny on every colour channel of a log-encoded copy, merged with OR.

    Light multiplies reflectance, so in the log domain a card border has the
    same step height in full sun and in deep shade, and one pair of thresholds
    fits both. Looking at each channel keeps borders that vanish in grayscale,
    such as a dark blue header on dark ground.
    """
    log = _log_encode(small)
    edges = np.zeros(small.shape[:2], np.uint8)
    for channel in cv2.split(log):
        edges |= cv2.Canny(channel, config.CANNY_LOW, config.CANNY_HIGH)
    return edges


def split_by_direction(small: np.ndarray, edges: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Split edge pixels into those on near-horizontal and near-vertical lines.

    The gradient is perpendicular to the edge. Without this split, Hough finds
    strong fake 'horizontal' lines hopping across the vertical bars of a
    barcode, and they crowd out the real card border.
    """
    log = _log_encode(small)
    gx = np.abs(cv2.Sobel(log, cv2.CV_32F, 1, 0)).max(axis=2)
    gy = np.abs(cv2.Sobel(log, cv2.CV_32F, 0, 1)).max(axis=2)
    return np.where(gy >= 0.8 * gx, edges, 0).astype(np.uint8), \
        np.where(gx >= 0.8 * gy, edges, 0).astype(np.uint8)


def _close_gaps(edges: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (config.EDGE_KERNEL, config.EDGE_KERNEL))
    return cv2.morphologyEx(cv2.dilate(edges, kernel), cv2.MORPH_CLOSE, kernel)


def contour_candidates(edges: np.ndarray, min_area: float, max_area: float) -> List[np.ndarray]:
    """Convex 4-corner polygons found among the edge contours."""
    cnts, _ = cv2.findContours(_close_gaps(edges), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    hulls = [cv2.convexHull(c) for c in cnts if len(c) >= 4]
    hulls = [c for c in hulls if min_area <= cv2.contourArea(c) <= max_area]
    hulls.sort(key=cv2.contourArea, reverse=True)
    quads = []
    for c in hulls[:10]:
        peri = cv2.arcLength(c, True)
        for eps in config.APPROX_EPS:  # progressively looser polygon fit
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quads.append(approx.reshape(4, 2).astype("float32"))
                break
    return quads


def _strongest_lines(segments, shape, keep: int):
    """Merge segments lying on the same line; keep the longest in total."""
    h, w = shape
    groups = []  # [total length, longest segment, its length]
    for s in sorted(segments, key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1])):
        p, q = np.float64(s[:2]), np.float64(s[2:])
        length = float(np.linalg.norm(q - p))
        for g in groups:
            a, b = np.float64(g[1][:2]), np.float64(g[1][2:])
            d = (b - a) / np.linalg.norm(b - a)
            off = [abs(d[0] * (e - a)[1] - d[1] * (e - a)[0]) for e in (p, q)]
            if max(off) < 0.006 * max(h, w):
                g[0] += length
                break
        else:
            groups.append([length, s])
    groups.sort(key=lambda g: -g[0])
    return [g[1] for g in groups[:keep]]


def hough_candidates(small: np.ndarray, edges: np.ndarray, min_area: float,
                     max_area: float) -> List[np.ndarray]:
    """Quads from every pair of 'horizontal' x pair of 'vertical' border lines."""
    h, w = edges.shape[:2]
    groups = []
    for is_vertical, part in enumerate(split_by_direction(small, edges)):
        segs = cv2.HoughLinesP(part, 1, np.pi / 360, threshold=40,
                               minLineLength=int(0.08 * min(h, w)), maxLineGap=12)
        segs = np.empty((0, 4)) if segs is None else segs.reshape(-1, 4)
        flat = np.abs(segs[:, 2] - segs[:, 0]) >= np.abs(segs[:, 3] - segs[:, 1])
        segs = segs[~flat if is_vertical else flat]
        groups.append(_strongest_lines(segs, (h, w), config.HOUGH_LINES))
    horiz, vert = groups

    margin = 0.02 * max(h, w)
    cross = {(i, j): line_intersection(a, b) for i, a in enumerate(horiz) for j, b in enumerate(vert)}
    quads = []
    for i1, i2 in combinations(range(len(horiz)), 2):
        for j1, j2 in combinations(range(len(vert)), 2):
            pts = [cross[i1, j1], cross[i1, j2], cross[i2, j2], cross[i2, j1]]
            if any(p is None for p in pts):
                continue
            quad = np.array(pts, dtype="float32")
            if quad.min() < -margin or quad[:, 0].max() > w + margin or quad[:, 1].max() > h + margin:
                continue
            if cv2.isContourConvex(quad) and min_area <= polygon_area(quad) <= max_area:
                quads.append(quad)
    return quads


def _side_points(quads: np.ndarray) -> np.ndarray:
    """Sample points along each side: (N, 4, SIDE_SAMPLES, 2)."""
    t = np.linspace(CORNER_SKIP, 1 - CORNER_SKIP, SIDE_SAMPLES)[None, None, :, None]
    return quads[:, :, None, :] * (1 - t) + np.roll(quads, -1, axis=1)[:, :, None, :] * t


def score_quads(quads: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Score = (mean side support) * (weakest side support) * sqrt(area).

    Support is the share of a side with an edge pixel within about 2 px.
    Quads with a side below ``MIN_SIDE_SUPPORT`` score 0.
    """
    h, w = edges.shape[:2]
    near = cv2.dilate(edges, np.ones((5, 5), np.uint8)) > 0
    pts = np.round(_side_points(quads)).astype(int)
    x, y = pts[..., 0], pts[..., 1]
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hit = near[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] & inside
    support = hit.mean(axis=2)
    area = np.array([polygon_area(q) for q in quads]) / (h * w)
    score = support.mean(axis=1) * support.min(axis=1) * np.sqrt(area)
    return np.where(support.min(axis=1) >= config.MIN_SIDE_SUPPORT, score, 0.0)


def refine_quad(quad: np.ndarray, edges: np.ndarray, reach: float = 4.0) -> np.ndarray:
    """Fit a line to the edge pixels along each side and intersect the lines.

    This gives sub-pixel corners, and it recovers the 'virtual' sharp corner of
    a card whose real corners are rounded.
    """
    ys, xs = np.nonzero(edges)
    px = np.stack([xs, ys], axis=1).astype("float32")
    lines = []
    for a, b in zip(quad, np.roll(quad, -1, axis=0)):
        length = float(np.linalg.norm(b - a))
        d = (b - a) / max(length, 1e-6)
        rel = px - a
        along = (rel @ d) / max(length, 1e-6)
        off = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
        pts = px[(off < reach) & (along > CORNER_SKIP) & (along < 1 - CORNER_SKIP)]
        if len(pts) < 20:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((x0, y0, x0 + 100 * vx, y0 + 100 * vy))
    corners = [line_intersection(lines[i - 1], lines[i]) for i in range(4)]
    if any(c is None for c in corners):
        return quad
    out = np.array(corners, dtype="float32")
    moved = np.linalg.norm(out - quad, axis=1).max()
    return out if moved < 0.1 * np.sqrt(polygon_area(quad)) else quad


def find_corners(image: np.ndarray, method: str = "auto",
                 min_area_frac: Optional[float] = None) -> Tuple[Optional[np.ndarray], np.ndarray, str]:
    """Return ``(corners, edges, detector)``; corners is None if nothing fits.

    ``method``: "contour", "hough", or "auto" (both propose, best score wins).
    """
    min_area_frac = config.MIN_AREA_FRAC if min_area_frac is None else min_area_frac
    small, scale = _downscale(image)
    frame = small.shape[0] * small.shape[1]
    limits = (min_area_frac * frame, config.MAX_AREA_FRAC * frame)
    edges = compute_edges(small)

    quads, names = [], []
    if method in ("auto", "contour"):
        found = contour_candidates(edges, *limits)
        quads += found
        names += ["contour"] * len(found)
    if method in ("auto", "hough"):
        found = hough_candidates(small, edges, *limits)
        quads += found
        names += ["hough"] * len(found)
    if not quads:
        return None, edges, method

    # Contours follow rounded corners, so line the sides up before scoring.
    reach = 0.015 * max(small.shape[:2])
    quads = [refine_quad(order_points(q), edges, reach) if n == "contour" else order_points(q)
             for q, n in zip(quads, names)]
    scores = score_quads(np.stack(quads), edges)
    best = int(np.argmax(scores))
    if scores[best] <= 0:
        return None, edges, method
    quad = order_points(refine_quad(quads[best], edges))
    # (x + 0.5) / scale - 0.5 maps pixel CENTRES between the two sizes
    return ((quad + 0.5) / scale - 0.5).astype("float32"), edges, names[best]


def select_corners_manually(image: np.ndarray):
    """Let the user click the 4 corners in an OpenCV window (needs a display)."""
    small, scale = _downscale(image, 900)
    canvas = small.copy()
    pts: list = []
    title = "Click 4 corners (any order), ENTER=confirm, R=reset, ESC=cancel"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, on_mouse)
    try:
        while True:
            view = canvas.copy()
            for p in pts:
                cv2.circle(view, p, 6, (0, 0, 255), -1)
            if len(pts) == 4:
                cv2.polylines(view, [order_points(np.array(pts)).astype(int)], True, (0, 255, 0), 2)
            cv2.imshow(title, view)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                return None
            if key in (ord("r"), ord("R")):
                pts.clear()
            if key in (13, 10) and len(pts) == 4:
                return order_points(np.array(pts, dtype="float32") / scale)
    finally:
        cv2.destroyAllWindows()
