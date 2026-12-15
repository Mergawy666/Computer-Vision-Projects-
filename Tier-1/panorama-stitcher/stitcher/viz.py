"""Debug / explanation images: matches, the image graph and the seam map."""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from .blend import best_index_map
from .stitch import StitchResult


def draw_matches(img_a: np.ndarray, img_b: np.ndarray, pts_a: np.ndarray, pts_b: np.ndarray,
                 inlier: np.ndarray, max_draw: int = 120, seed: int = 0) -> np.ndarray:
    """Side-by-side view; inliers in green, RANSAC-rejected matches in red."""
    h = max(img_a.shape[0], img_b.shape[0])
    canvas = np.zeros((h, img_a.shape[1] + img_b.shape[1], 3), np.uint8)
    canvas[: img_a.shape[0], : img_a.shape[1]] = img_a
    canvas[: img_b.shape[0], img_a.shape[1]:] = img_b
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pts_a))
    if len(idx) > max_draw:
        idx = rng.choice(idx, max_draw, replace=False)
    off = img_a.shape[1]
    for k in idx:
        col = (0, 220, 0) if inlier[k] else (0, 0, 255)
        p, q = tuple(int(v) for v in pts_a[k]), (int(pts_b[k][0]) + off, int(pts_b[k][1]))
        cv2.line(canvas, p, q, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 3, col, -1)
        cv2.circle(canvas, q, 3, col, -1)
    return canvas


def edge_image(res: StitchResult, e) -> np.ndarray:
    """Match visualisation for one graph edge (photo i on the left, photo j on the right)."""
    fi, fj = res.features[e.i], res.features[e.j]
    return draw_matches(res.images[e.i], res.images[e.j], fi.pts[e.ia], fj.pts[e.ib], e.mask)


def draw_graph(res: StitchResult, names: Optional[Sequence[str]] = None, thumb: int = 150) -> np.ndarray:
    """Photos placed left-to-right in the recovered order, linked by their overlaps.

    Thick green = links used for alignment (maximum spanning tree), thin grey =
    other valid overlaps, red thumbnails = photos that were left out.
    """
    n = len(res.images)
    names = list(names) if names else [str(i) for i in range(n)]
    cols = res.order + res.dropped
    gap = 40
    W = len(cols) * (thumb + gap) + gap
    H = thumb + 190
    canvas = np.full((H, W, 3), 245, np.uint8)
    pos = {}
    for c, i in enumerate(cols):
        im = res.images[i]
        s = thumb / im.shape[1]
        small = cv2.resize(im, (thumb, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        x0, y0 = gap + c * (thumb + gap), 130
        canvas[y0:y0 + small.shape[0], x0:x0 + thumb] = small
        dropped = i in res.dropped
        cv2.rectangle(canvas, (x0, y0), (x0 + thumb, y0 + small.shape[0]), (0, 0, 220) if dropped else (60, 60, 60), 3 if dropped else 1)
        label = names[i][:18] + (" (left out)" if dropped else "") + (" [ref]" if i == res.reference else "")
        cv2.putText(canvas, label, (x0, y0 + small.shape[0] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1, cv2.LINE_AA)
        pos[i] = (x0 + thumb // 2, y0)
    tree = {frozenset((e.i, e.j)) for e in res.tree}
    for e in res.edges:
        a, b = pos[e.i], pos[e.j]
        used = frozenset((e.i, e.j)) in tree
        mid = ((a[0] + b[0]) // 2, 125 - 30 - 12 * abs(res.order.index(e.i) - res.order.index(e.j)))
        pts = np.array([a, mid, b], np.int32)
        cv2.polylines(canvas, [pts], False, (0, 150, 0) if used else (170, 170, 170), 3 if used else 1, cv2.LINE_AA)
        cv2.putText(canvas, str(e.inliers), (mid[0] - 12, mid[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 110, 0) if used else (120, 120, 120), 1, cv2.LINE_AA)
    return canvas


def seam_map(res: StitchResult) -> np.ndarray:
    """Which photo supplies each part of the panorama (before cropping)."""
    from .blend import best_index_map
    plist = [res.patches[i] for i in res.used]
    best = best_index_map(plist, res.canvas_size)
    palette = np.array([[230, 120, 60], [60, 180, 75], [60, 60, 230], [200, 200, 50], [200, 80, 200],
                        [50, 200, 200], [140, 140, 140], [90, 120, 255]], np.uint8)
    vis = np.zeros((*best.shape, 3), np.uint8)
    ok = best >= 0
    vis[ok] = palette[best[ok] % len(palette)]
    return vis
