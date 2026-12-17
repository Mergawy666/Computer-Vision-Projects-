"""From an outline in pixels to length and width in millimetres.

Step 1 - back-projection. The homography maps the outline onto the table plane.

Step 2 - height correction. The outline of a fruit is not *on* the table: it is
about half the fruit's height above it, closer to the camera, so step 1 reads too
large (by about 10 % for a 75 mm tomato photographed from 40 cm). Away from the
photo centre the fruit is also seen at an angle, which stretches its outline.
For an ellipsoid resting on the table both effects have a simple form. With

    D    camera height             c  height of the fruit's centre above the table
    phi  angle between the line of sight and the vertical
    S    the outline as an ellipse matrix: half-extent along a unit vector u = sqrt(u' S u)
    e    horizontal unit vector from the camera towards the fruit

    S_seen = (S_true + (c tan phi)^2 e e') / (1 - 2 c / D)

(exact straight below the camera, a close approximation elsewhere). Solving for
S_true gives a linear map that is applied to the outline itself, so fruit of any
shape can be corrected.

Step 3 - length and width are the sides of the rotated bounding rectangle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .calibrate import Calibration
from .config import Config


@dataclass
class Measurement:
    length_mm: float
    width_mm: float
    raw_length_mm: float           # on the table plane, before the height correction
    raw_width_mm: float
    centre_mm: np.ndarray
    axis: np.ndarray               # unit vector of the length direction, on the table
    box_px: np.ndarray             # rotated bounding box in image pixels
    solidity: float

    @property
    def aspect(self) -> float:
        return self.length_mm / max(self.width_mm, 1e-6)


ROUND_SOLIDITY = 0.95


def bounding_box(pts: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """Rotated bounding rectangle: length, width, direction of the length.

    Convex items (apples, lemons) use the main axis of their area. The smallest rectangle
    would be decided by single edge pixels there: on a nearly round fruit it flips by 45
    degrees between two photos. Curved items (bananas) use the smallest rectangle.
    """
    contour = pts.astype(np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(contour)
    m = cv2.moments(contour)
    if m["m00"] > ROUND_SOLIDITY * cv2.contourArea(hull) > 0:
        t = 0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])
        axis = np.array([np.cos(t), np.sin(t)])
        length, width = float(np.ptp(pts @ axis)), float(np.ptp(pts @ np.array([-axis[1], axis[0]])))
        return (length, width, axis) if length >= width else (width, length, np.array([-axis[1], axis[0]]))
    q = cv2.boxPoints(cv2.minAreaRect(cv2.convexHull(pts.astype(np.float32)))).astype(np.float64)
    e0, e1 = q[1] - q[0], q[2] - q[1]
    if np.linalg.norm(e0) < np.linalg.norm(e1):
        e0, e1 = e1, e0
    length, width = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    return length, width, e0 / max(length, 1e-9)


def _sqrtm(S: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.maximum(w, 1e-9))) @ V.T


def height_correction(pts: np.ndarray, thickness: float, cam_xy: np.ndarray, cam_h: float, height_ratio: float) -> np.ndarray:
    """Undo the enlargement and stretch caused by the height of the item (see the module docstring).

    ``thickness`` is the diameter of the largest circle that fits into the outline.
    """
    m = cv2.moments(pts.astype(np.float32).reshape(-1, 1, 2))
    if m["m00"] <= 0:
        return pts
    centre = np.array([m["m10"], m["m01"]]) / m["m00"]
    S_seen = 4 * np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    # c belongs to the true thickness, which is smaller than the seen one: solve t = seen * sqrt(1 - h t / D)
    h = height_ratio / cam_h
    true_thickness = 0.5 * (-h * thickness ** 2 + np.sqrt((h * thickness ** 2) ** 2 + 4 * thickness ** 2))
    c = 0.5 * height_ratio * true_thickness
    shrink2 = max(1 - 2 * c / cam_h, 0.25)
    S = S_seen * shrink2
    offset = (centre - cam_xy) / cam_h                        # = tan(phi) * e
    S_true = S - c * c * np.outer(offset, offset)
    if np.linalg.eigvalsh(S_true)[0] < 0.4 * np.linalg.eigvalsh(S)[0]:
        S_true = S                                            # extreme viewing angle: only undo the enlargement
    root = _sqrtm(S_seen)
    inv = np.linalg.inv(root)
    A = inv @ _sqrtm(root @ S_true @ root) @ inv              # the symmetric map that turns S_seen into S_true
    return centre + (pts - centre) @ A.T


def measure(contour: np.ndarray, calib: Calibration, cfg: Config) -> Optional[Measurement]:
    pts_px = contour.reshape(-1, 2).astype(np.float64)
    if len(pts_px) < 5 or cv2.contourArea(contour) <= 0:
        return None
    raw = calib.to_mm(pts_px)
    mid = pts_px.mean(axis=0)
    pixel = float(np.linalg.norm(np.diff(calib.to_mm([mid, mid + [1, 0]]), axis=0)))
    raw_l, raw_w, axis = bounding_box(raw)
    if raw_w <= 0:
        return None

    pts = raw
    if cfg.correct_height and calib.camera_height_mm:
        x, y, w, h = cv2.boundingRect(contour)
        m = np.zeros((h + 2, w + 2), np.uint8)
        cv2.drawContours(m, [contour - [x - 1, y - 1]], -1, 255, -1)
        thickness = 2 * float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max()) * pixel
        pts = height_correction(raw, thickness, calib.camera_xy_mm, calib.camera_height_mm, cfg.height_ratio)
    length, width, axis = bounding_box(pts)

    # box for drawing: around the outline as seen, in the direction of the measured length
    normal = np.array([-axis[1], axis[0]])
    a, b = raw @ axis, raw @ normal
    box = np.array([axis * p + normal * q for p, q in ((a.min(), b.min()), (a.max(), b.min()), (a.max(), b.max()), (a.min(), b.max()))])
    hull = cv2.contourArea(cv2.convexHull(contour))
    # contours run through pixel centres, so half a pixel is missing on every side
    return Measurement(length + pixel, width + pixel, raw_l + pixel, raw_w + pixel, box.mean(axis=0), axis,
                       calib.to_px(box).astype(np.float32), float(cv2.contourArea(contour) / max(hull, 1e-6)))
