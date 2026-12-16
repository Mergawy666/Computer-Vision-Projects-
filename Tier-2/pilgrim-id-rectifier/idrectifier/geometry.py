"""Small geometry helpers shared by the detection and warping steps."""

from __future__ import annotations

import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """Return 4 points ordered top-left, top-right, bottom-right, bottom-left.

    The points are sorted by angle around their centre (clockwise on screen),
    starting from the one with the smallest x+y. Unlike the plain sum /
    difference trick this never returns the same corner twice, which matters
    for a card lying at about 45 degrees.
    """
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def polygon_area(pts: np.ndarray) -> float:
    """Area of a polygon given as (N, 2) points (shoelace formula)."""
    pts = np.asarray(pts, dtype="float64").reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def inset_quad(pts: np.ndarray, frac: float) -> np.ndarray:
    """Move every side of an ordered quad inwards by ``frac`` of the card.

    Done in card space, through the homography, so the trim is even in the
    flattened image even when the photo has strong perspective.
    """
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    if frac <= 0:
        return pts
    edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    w, h = max(edges[0], edges[2]), max(edges[1], edges[3])
    d = frac * min(w, h)
    page = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype="float32")
    inner = np.array([[d, d], [w - d, d], [w - d, h - d], [d, h - d]], dtype="float32")
    H = cv2.getPerspectiveTransform(page, pts)
    return cv2.perspectiveTransform(inner[None], H)[0]


def line_intersection(l1, l2):
    """Intersection of two infinite lines, each given as (x1, y1, x2, y2).

    Returns None for (near-)parallel lines. Uses homogeneous coordinates.
    """
    a = np.cross([l1[0], l1[1], 1.0], [l1[2], l1[3], 1.0])
    b = np.cross([l2[0], l2[1], 1.0], [l2[2], l2[3], 1.0])
    p = np.cross(a, b)
    if abs(p[2]) < 1e-9:
        return None
    return float(p[0] / p[2]), float(p[1] / p[2])
