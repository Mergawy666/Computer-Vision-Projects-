"""End-to-end scan pipeline: detect -> rectify -> enhance."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from . import config
from .detect import find_corners_contour, find_corners_hough, select_corners_manually
from .enhance import enhance
from .geometry import inset_quad
from .warp import four_point_transform

log = logging.getLogger("docscan")

METHODS = ("auto", "contour", "hough", "manual")


@dataclass
class ScanResult:
    corners: np.ndarray               # (4, 2) TL, TR, BR, BL in original coords
    method: str                       # which detector produced the corners
    warped: np.ndarray                # rectified colour image
    final: np.ndarray                 # enhanced output
    edges: Optional[np.ndarray] = None
    found: bool = True                # False if we fell back to the full frame
    debug: Dict[str, np.ndarray] = field(default_factory=dict)


def draw_outline(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    out = image.copy()
    t = max(2, image.shape[1] // 300)
    cv2.polylines(out, [corners.astype(int)], True, (0, 255, 0), t)
    for p in corners.astype(int):
        cv2.circle(out, tuple(p), t * 3, (0, 0, 255), -1)
    return out


def scan_image(image: np.ndarray, mode: str = "bw", method: str = "auto",
               aspect: Optional[float] = None) -> ScanResult:
    """Scan a single BGR image. See ``METHODS`` and ``enhance.MODES``."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")

    corners, edges, used = None, None, method

    if method == "manual":
        corners = select_corners_manually(image)
    elif method == "hough":
        corners, edges = find_corners_hough(image)
    elif method == "contour":
        corners, edges = find_corners_contour(image)
    else:  # auto: contour first, Hough as a backup
        corners, edges = find_corners_contour(image)
        used = "contour"
        if corners is None:
            corners, edges = find_corners_hough(image)
            used = "hough"

    found = corners is not None
    if not found:
        log.warning("No document outline found - using the full frame.")
        h, w = image.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
        used = "fullframe"

    # Corners stay as detected; only the crop is trimmed (paper edges are never
    # perfectly straight, so an exact crop leaves slivers of desk).
    crop = inset_quad(corners, config.CROP_INSET) if found else corners
    warped = four_point_transform(image, crop, aspect)
    final = enhance(warped, mode)
    res = ScanResult(corners, used, warped, final, edges, found)
    res.debug = {"outline": draw_outline(image, corners), "warped": warped}
    if edges is not None:
        res.debug["edges"] = edges
    return res


def scan_file(path: str | Path, **kwargs) -> ScanResult:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return scan_image(image, **kwargs)
