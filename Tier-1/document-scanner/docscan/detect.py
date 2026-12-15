"""Page / card corner detection.

Two strategies are provided:

* ``find_corners_contour`` - Canny edges -> contours -> 4-point polygon.
* ``find_corners_hough``   - Hough line segments -> pick the four border lines
  -> intersect them. More tolerant of broken edges and rounded corners.

Both work on a downscaled copy of the image (faster, less noise) and return
corners in the coordinates of the ORIGINAL image, ordered TL, TR, BR, BL.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from . import config
from .geometry import line_intersection, order_points, polygon_area


def _downscale(image: np.ndarray, work_height: Optional[int] = None):
    work_height = work_height or config.WORK_HEIGHT
    h = image.shape[0]
    scale = work_height / float(h) if h > work_height else 1.0
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else image.copy()
    return small, scale


def compute_edges(small: np.ndarray) -> np.ndarray:
    """Grayscale -> blur -> Canny with thresholds derived from the median."""
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    gray = cv2.GaussianBlur(gray, (config.BLUR_KSIZE, config.BLUR_KSIZE), 0)
    med = float(np.median(gray))
    lo = int(max(0, config.CANNY_LOW_FACTOR * med))
    hi = int(min(255, config.CANNY_HIGH_FACTOR * med))
    edges = cv2.Canny(gray, lo, max(hi, lo + 30))
    # Close small gaps so the page outline becomes one connected contour.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (config.EDGE_KERNEL, config.EDGE_KERNEL))
    return cv2.morphologyEx(cv2.dilate(edges, kernel), cv2.MORPH_CLOSE, kernel)


def _quad_from_contours(contours, min_area: float, max_area: float) -> Optional[np.ndarray]:
    """Pick a 4-corner polygon between ``min_area`` and ``max_area`` pixels.

    ``max_area`` rejects the image frame itself (a blob covering the whole
    picture is not a document).
    """
    contours = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]
    contours.sort(key=cv2.contourArea, reverse=True)
    for c in contours[:10]:
        peri = cv2.arcLength(c, True)
        for eps in config.APPROX_EPS:  # progressively looser polygon fit
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return approx.reshape(4, 2).astype("float32")
    # Fallback: rotated bounding box of the biggest blob.
    if contours:
        return cv2.boxPoints(cv2.minAreaRect(contours[0])).astype("float32")
    return None


def find_corners_contour(image: np.ndarray, min_area_frac: Optional[float] = None):
    """Find the document quad via edges + contours.

    Returns ``(corners, edges)``; ``corners`` is None if nothing plausible
    was found. ``edges`` is the edge map (small scale) for debug output.
    """
    min_area_frac = config.MIN_AREA_FRAC if min_area_frac is None else min_area_frac
    small, scale = _downscale(image)
    frame = small.shape[0] * small.shape[1]
    min_area, max_area = min_area_frac * frame, config.MAX_AREA_FRAC * frame
    edges = compute_edges(small)

    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    quad = _quad_from_contours(cnts, min_area, max_area)

    if quad is None:
        # Second attempt: bright paper on a darker background -> Otsu mask.
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        quad = _quad_from_contours(cnts, min_area, max_area)

    if quad is None:
        return None, edges
    return order_points(quad / scale), edges


def find_corners_hough(image: np.ndarray, min_area_frac: Optional[float] = None):
    """Find the document quad by intersecting the four border lines (stretch goal).

    Segments from the probabilistic Hough transform are split into
    near-horizontal and near-vertical groups; the outermost long segment of
    each side is taken as that border. Returns ``(corners, edges)``.
    """
    min_area_frac = config.MIN_AREA_FRAC if min_area_frac is None else min_area_frac
    small, scale = _downscale(image)
    h, w = small.shape[:2]
    edges = compute_edges(small)

    min_len = 0.25 * min(h, w)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=int(min_len), maxLineGap=20)
    if segs is None:
        return None, edges

    horiz, vert = [], []
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        ang = min(ang, 180 - ang)  # 0 = horizontal, 90 = vertical
        (horiz if ang < 45 else vert).append((x1, y1, x2, y2))
    if len(horiz) < 2 or len(vert) < 2:
        return None, edges

    def mid_y(s):
        return (s[1] + s[3]) / 2.0

    def mid_x(s):
        return (s[0] + s[2]) / 2.0

    top, bottom = min(horiz, key=mid_y), max(horiz, key=mid_y)
    left, right = min(vert, key=mid_x), max(vert, key=mid_x)

    pts = [line_intersection(top, left), line_intersection(top, right),
           line_intersection(bottom, right), line_intersection(bottom, left)]
    if any(p is None for p in pts):
        return None, edges
    quad = np.array(pts, dtype="float32")

    # Sanity checks: inside (a margin around) the frame and big enough.
    margin = 0.1 * max(h, w)
    inside = (quad[:, 0] > -margin).all() and (quad[:, 0] < w + margin).all() \
        and (quad[:, 1] > -margin).all() and (quad[:, 1] < h + margin).all()
    if not inside or polygon_area(quad) < min_area_frac * h * w:
        return None, edges
    return order_points(quad / scale), edges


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
