"""Small geometry helpers shared by the detection and warping steps."""

from __future__ import annotations

import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """Return 4 points ordered top-left, top-right, bottom-right, bottom-left.

    Uses the classic sum / difference trick:
      * top-left has the smallest x+y, bottom-right the largest
      * top-right has the smallest y-x, bottom-left the largest
    """
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype="float32",
    )


def polygon_area(pts: np.ndarray) -> float:
    """Area of a polygon given as (N, 2) points (shoelace formula)."""
    pts = np.asarray(pts, dtype="float64").reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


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
